//! Calls a model wrote in a drifted envelope, read back.
//!
//! The grammar of calls binds a reply from the marker that opens a call
//! ([`ToolFormat::trigger`]) on, so a call that opens with the marker has no
//! other shape than the format's. A model may drift from the format where no
//! rule binds it, though: Qwen's models now and then leave the marker out and
//! write the inner part of a call at once (`<function=NAME>`), which
//! llama-server takes as a call for Qwen3-Coder (`common/parsers/qwen3-coder.cpp`).
//! Such text is read back as a call when it is one, apart from the slips
//! below, of a tool the request offers:
//!
//! - the envelope: the marker, the white space of the format and the tag that
//!   closes the marker may be missing, and the end of the reply may cut the
//!   tags that close the last value and the call;
//! - the arguments: each is a property of the tool's schema, once, the
//!   required ones all there, typed by the schema as the arguments of a call
//!   in the format are ([`ValueTypes`]);
//! - JSON slips in a value that is JSON: commas before a closing bracket,
//!   strings in single quotes, Python's `True`, `False` and `None`, and
//!   brackets the end of the value left open.
//!
//! Anything else stays text.

use std::collections::HashMap;

use ares_api::{Json, ToolFormat};
use ares_grammar::calls::ValueTypes;

use crate::sorter::{is_space, partial_suffix};

/// The pieces of the format without the white space around them, as a
/// drifted call writes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Drift {
    /// What opens the inner part of a call (`<function=`).
    pub opener: String,
    name_close: String,
    param_open: String,
    key_close: String,
    param_close: String,
    /// What closes the inner part (`</function>`).
    pub inner_close: String,
    /// What closes the marker (`</tool_call>`), if the format closes it.
    pub outer_close: Option<String>,
}

impl Drift {
    /// The drifted form of `format`, or `None` when the format has no inner
    /// part after its marker.
    pub fn of(format: &ToolFormat) -> Option<Self> {
        if format.dsml.is_some() {
            return None;
        }
        let trim = |piece: &str| piece.trim_matches(is_space).to_owned();
        let opener = trim(format.after_trigger());
        let close = trim(&format.call_close);
        let (inner_close, outer_close) = match close.rsplit_once(is_space) {
            Some((inner, outer)) => (trim(inner), Some(outer.to_owned())),
            None => (close, None),
        };
        let drift = Self {
            opener,
            name_close: trim(&format.name_close),
            param_open: trim(&format.param_open),
            key_close: trim(&format.key_close),
            param_close: trim(&format.param_close),
            inner_close,
            outer_close,
        };
        let pieces = [&drift.opener, &drift.name_close, &drift.param_open, &drift.key_close];
        (pieces.iter().all(|piece| !piece.is_empty())
            && !drift.param_close.is_empty()
            && !drift.inner_close.is_empty()
            && drift.opener != format.trigger())
        .then_some(drift)
    }

    /// The name of the tool in `text`, which starts after the opener: `None`
    /// while the text may still become a name, `Some(None)` when it cannot,
    /// and the name with the length of the text up to the end of its tag.
    pub fn name(&self, text: &str, finished: bool) -> Option<Option<(String, usize)>> {
        let no_name = |name: &str| name.contains(|c: char| c.is_whitespace() || c == '<');
        match text.find(&self.name_close) {
            Some(at) if at == 0 || no_name(&text[..at]) => Some(None),
            Some(at) => Some(Some((text[..at].to_owned(), at + self.name_close.len()))),
            None if finished || no_name(text) => Some(None),
            None => None,
        }
    }

    /// Where the inner part of a call ends in `body` (the text after the tag
    /// of the name): the length of the body before the tag that closes it, the
    /// length with the tag, the white space and the tag that closes the marker
    /// after it, and whether the end of the reply cut it. `None` while the text
    /// that follows may still be part of the end. At the end of a reply
    /// (`finished`) the closing tags may be missing: the whole body is the call.
    pub fn end(&self, body: &str, finished: bool) -> Option<(usize, usize, bool)> {
        let Some(at) = body.find(&self.inner_close) else {
            // The end may have cut the closing tag itself.
            let cut = body.len() - partial_suffix(body, &self.inner_close);
            return finished.then_some((cut, body.len(), true));
        };
        let after = at + self.inner_close.len();
        let Some(outer) = &self.outer_close else { return Some((at, after, false)) };
        let rest = &body[after..];
        let space = rest.len() - rest.trim_start_matches(is_space).len();
        let tail = &rest[space..];
        if tail.starts_with(outer.as_str()) {
            Some((at, after + space + outer.len(), false))
        } else if !finished && outer.starts_with(tail) {
            // The tag that closes the marker may still come.
            None
        } else {
            Some((at, after, false))
        }
    }

    /// Whether `body`, the start of the text after the tag of the name with
    /// no end of the call in it yet, may still become arguments of a call of
    /// a tool with the schema `schema`: each argument opens with its tag, names
    /// a property of the schema, and after the tag that closes its value comes
    /// the next one or the end. `false` only where [`arguments`](Self::arguments)
    /// would refuse the body however it goes on, so the call is decided early
    /// and the same.
    pub fn may_be_arguments(&self, schema: &Json, body: &str) -> bool {
        let properties = schema.get("properties").and_then(Json::as_object).unwrap_or(&[]);
        // What follows the end of the call is not the call's.
        let body = body.find(&self.inner_close).map_or(body, |at| &body[..at]);
        let mut rest = body.trim_start_matches(is_space);
        loop {
            let Some(after_open) = rest.strip_prefix(self.param_open.as_str()) else {
                // The start of the next argument or of the end of the call, or
                // the start of an argument the end of the reply cuts.
                let before_end = &rest[..rest.len() - partial_suffix(rest, &self.inner_close)];
                return self.param_open.starts_with(rest)
                    || self.inner_close.starts_with(rest)
                    || self.param_open.starts_with(before_end);
            };
            let Some(key_end) = after_open.find(&self.key_close) else { return true };
            if !properties.iter().any(|(name, _)| *name == after_open[..key_end]) {
                return false;
            }
            let value = &after_open[key_end + self.key_close.len()..];
            let Some(at) = value.find(&self.param_close) else { return true };
            rest = value[at + self.param_close.len()..].trim_start_matches(is_space);
        }
    }

    /// The arguments of a call of a tool with the schema `schema` whose inner
    /// part between the tag of the name and its closing tag is `body`, which
    /// the end of the reply may have `cut`: an object, or `None` when the body
    /// is not arguments of that tool.
    pub fn arguments(&self, schema: &Json, body: &str, cut: bool) -> Option<Json> {
        let properties = schema.get("properties").and_then(Json::as_object).unwrap_or(&[]);
        let mut arguments: Vec<(String, Json)> = Vec::new();
        let mut rest = body.trim_start_matches(is_space);
        while !rest.is_empty() {
            let Some(after_open) = rest.strip_prefix(self.param_open.as_str()) else {
                // The end of the reply may cut the next argument in its tag;
                // anything else is not an argument.
                if cut && self.param_open.starts_with(rest) {
                    break;
                }
                return None;
            };
            let Some(key_end) = after_open.find(&self.key_close) else {
                if cut {
                    break;
                }
                return None;
            };
            let key = &after_open[..key_end];
            if !properties.iter().any(|(name, _)| name == key)
                || arguments.iter().any(|(name, _)| name == key)
            {
                return None;
            }
            let value_and_rest = &after_open[key_end + self.key_close.len()..];
            let (raw, next) = match value_and_rest.find(&self.param_close) {
                Some(at) => (&value_and_rest[..at], &value_and_rest[at + self.param_close.len()..]),
                // The end of the reply cut the tag that closes the value.
                None if cut => {
                    let held = partial_suffix(value_and_rest, &format!("\n{}", self.param_close));
                    (&value_and_rest[..value_and_rest.len() - held], "")
                }
                None => return None,
            };
            // The line breaks of the format around a value are not the value's.
            let raw = raw.strip_prefix('\n').unwrap_or(raw);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            arguments.push((key.to_owned(), typed(ValueTypes::of(Some(schema), key), raw)?));
            rest = next.trim_start_matches(is_space);
        }
        let required = schema.get("required").and_then(Json::as_array).unwrap_or(&[]);
        let all_there = required
            .iter()
            .filter_map(Json::as_str)
            .all(|name| arguments.iter().any(|(key, _)| key == name));
        all_there.then_some(Json::Object(arguments))
    }
}

/// A value of the kinds `kinds` written as `raw`, as the reader of a call in
/// the format reads it: a string as it is, and for a value that may be a
/// string or something else, JSON of a kind the schema allows or else the
/// string. A value that cannot be a string is JSON of an allowed kind, after
/// its slips are repaired, or not a value at all.
fn typed(kinds: ValueTypes, raw: &str) -> Option<Json> {
    if kinds.only_string() {
        return Some(Json::String(raw.to_owned()));
    }
    let json = serde_json::from_str::<Json>(raw).ok();
    let json = if kinds.has_string() { json } else { json.or_else(|| repaired(raw)) };
    match json {
        Some(value) if !matches!(value, Json::String(_)) && kinds.allows(&value) => Some(value),
        _ if kinds.has_string() => Some(Json::String(raw.to_owned())),
        _ => None,
    }
}

/// `text` as JSON after the slips a model makes are repaired: a comma before
/// a closing bracket, a string in single quotes, Python's literals, and the
/// brackets the end of the text left open. `None` when it is still not JSON.
pub(crate) fn repaired(text: &str) -> Option<Json> {
    let mut out = String::with_capacity(text.len() + 8);
    let mut open: Vec<char> = Vec::new();
    let mut chars = text.trim().chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' => {
                out.push('"');
                let mut closed = false;
                while let Some(inner) = chars.next() {
                    match inner {
                        '\\' => {
                            let escaped = chars.next()?;
                            if escaped == '\'' {
                                out.push('\'');
                            } else {
                                out.push('\\');
                                out.push(escaped);
                            }
                        }
                        quote if quote == c => {
                            closed = true;
                            break;
                        }
                        '"' => out.push_str("\\\""),
                        other => out.push(other),
                    }
                }
                if !closed {
                    return None;
                }
                out.push('"');
            }
            '{' | '[' => {
                open.push(if c == '{' { '}' } else { ']' });
                out.push(c);
            }
            '}' | ']' => {
                if open.pop() != Some(c) {
                    return None;
                }
                // A comma before the closing bracket.
                let kept = out.trim_end_matches(is_space).len();
                if out[..kept].ends_with(',') {
                    out.truncate(kept - 1);
                }
                out.push(c);
            }
            c if c.is_ascii_alphabetic() => {
                let mut word = String::from(c);
                while let Some(&next) = chars.peek() {
                    if !next.is_ascii_alphanumeric() {
                        break;
                    }
                    word.push(next);
                    chars.next();
                }
                out.push_str(match word.as_str() {
                    "True" => "true",
                    "False" => "false",
                    "None" => "null",
                    other => other,
                });
            }
            other => out.push(other),
        }
    }
    let kept = out.trim_end_matches(is_space).len();
    if !open.is_empty() && out[..kept].ends_with(',') {
        out.truncate(kept - 1);
    }
    while let Some(close) = open.pop() {
        out.push(close);
    }
    serde_json::from_str(&out).ok()
}

/// A call of the form with one JSON object, written without its marker.
///
/// A model whose template writes `<tool_call>{"name": ..., "arguments": {...}}
/// </tool_call>` now and then writes the object alone, bare or in a code
/// fence. It is read back as a call when the reply begins with it (white space
/// and the fence apart) and is calls and nothing else to its end: an example
/// in the middle of an explanation, or after a sentence that may announce one
/// ("here is what the call looks like"), is not one. Each call is an object of
/// exactly the two keys of the format: the name of a tool of the request, and
/// its arguments as an object
/// that is the tool's (keys of its schema, the required ones all there, each
/// value of a kind the schema allows, one of its `enum` or its `const`, within
/// its bounds of number and string length; the rest of the schema's keywords
/// are not looked at). Anything else stays text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonDrift {
    name_key: String,
    arguments_key: String,
}

/// What a text that starts with `{` may become.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Opening {
    /// The start of a call's object, with the name of a tool.
    Call(String),
    /// Too short to tell.
    Maybe,
    /// Not the start of one.
    No,
}

impl JsonDrift {
    /// The keys of the form `format` writes, or `None` for a format that does
    /// not write one JSON object.
    pub fn of(format: &ToolFormat) -> Option<Self> {
        if !format.json_arguments() {
            return None;
        }
        // `{"name": "` opens the object up to the name; `", "arguments": `
        // follows the name.
        let name_key = quoted_word(format.after_trigger())?;
        let after_comma = format.name_close.split_once(',')?.1;
        let arguments_key = quoted_word(after_comma)?;
        (name_key != arguments_key).then_some(Self { name_key, arguments_key })
    }

    /// What `text`, which starts with `{`, may become: the opening of an
    /// object whose first key is the name's, with the name of a tool.
    pub fn opening(&self, text: &str) -> Opening {
        let mut at = 1;
        let skip = |at: &mut usize| {
            *at += text[*at..].len() - text[*at..].trim_start_matches(is_space).len()
        };
        let expect = |at: &mut usize, piece: &str| -> Option<bool> {
            let rest = &text[*at..];
            if rest.starts_with(piece) {
                *at += piece.len();
                Some(true)
            } else if piece.starts_with(rest) {
                None
            } else {
                Some(false)
            }
        };
        skip(&mut at);
        for piece in [format!("\"{}\"", self.name_key), ":".to_owned()] {
            match expect(&mut at, &piece) {
                None => return Opening::Maybe,
                Some(false) => return Opening::No,
                Some(true) => skip(&mut at),
            }
        }
        match expect(&mut at, "\"") {
            None => return Opening::Maybe,
            Some(false) => return Opening::No,
            Some(true) => {}
        }
        let rest = &text[at..];
        match rest.find('"') {
            Some(end)
                if end > 0 && !rest[..end].contains(|c: char| c == '\\' || c.is_control()) =>
            {
                Opening::Call(rest[..end].to_owned())
            }
            Some(_) => Opening::No,
            None if rest.contains(|c: char| c == '\\' || c.is_control()) => Opening::No,
            None => Opening::Maybe,
        }
    }

    /// The byte length of the JSON object `text` starts with, if it has ended.
    pub fn object_end(text: &str) -> Option<usize> {
        let (mut depth, mut in_string, mut escaped) = (0u32, false, false);
        for (at, c) in text.char_indices() {
            if in_string {
                match (escaped, c) {
                    (true, _) => escaped = false,
                    (false, '\\') => escaped = true,
                    (false, '"') => in_string = false,
                    _ => {}
                }
                continue;
            }
            match c {
                '"' => in_string = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(at + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// The call `object` is: the name of the tool and its arguments, when the
    /// object has exactly the keys of the form and the arguments are the
    /// tool's.
    pub fn call(&self, schemas: &HashMap<String, Json>, object: &str) -> Option<(String, Json)> {
        let Json::Object(members) = serde_json::from_str::<Json>(object).ok()? else {
            return None;
        };
        if members.len() != 2 {
            return None;
        }
        let name = members.iter().find(|(key, _)| *key == self.name_key)?.1.as_str()?.to_owned();
        let arguments = &members.iter().find(|(key, _)| *key == self.arguments_key)?.1;
        let schema = schemas.get(&name)?;
        let given = arguments.as_object()?;
        let properties = schema.get("properties").and_then(Json::as_object).unwrap_or(&[]);
        let known = |key: &str| properties.iter().any(|(name, _)| name == key);
        let typed = given.iter().all(|(key, value)| {
            known(key) && ares_grammar::calls::admits(Some(schema), key, value)
        });
        let once =
            given.iter().enumerate().all(|(i, (key, _))| given[..i].iter().all(|(k, _)| k != key));
        let required = schema.get("required").and_then(Json::as_array).unwrap_or(&[]);
        let all_there = required
            .iter()
            .filter_map(Json::as_str)
            .all(|name| given.iter().any(|(key, _)| key == name));
        (typed && once && all_there).then(|| (name, arguments.clone()))
    }
}

/// The word between the first pair of double quotes of `text`.
fn quoted_word(text: &str) -> Option<String> {
    let start = text.find('"')? + 1;
    let len = text[start..].find('"')?;
    let word = &text[start..start + len];
    (!word.is_empty() && !word.contains(|c: char| c == '\\' || c.is_whitespace()))
        .then(|| word.to_owned())
}
