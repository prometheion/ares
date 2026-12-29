//! What a value is as text: in the prompt, as Python's `str` and `repr` write it, and as JSON.

use std::borrow::Cow;
use std::fmt::Write as _;

use minijinja::value::ValueKind;
use minijinja::{Error, ErrorKind, Value};

use super::budget;
use super::functions::unsupported;
use crate::json::{float_json, float_repr, write_string};

/// How an expression `{{ ... }}` is written into the prompt: strings and
/// numbers as they are, booleans as Python writes them, a list as its items one
/// after the other; none, undefined and mappings write nothing.
pub(super) fn write_value(out: &mut minijinja::Output, value: &Value) -> Result<(), Error> {
    match value.kind() {
        ValueKind::Undefined | ValueKind::None | ValueKind::Map => budget::steps(1),
        ValueKind::Bool | ValueKind::Number | ValueKind::String => {
            let text = text_of(value)?;
            budget::bytes(text.len())?;
            out.write_str(&text).map_err(|_| Error::from(ErrorKind::WriteFailure))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            for item in value.try_iter()? {
                budget::visit()?;
                write_value(out, &item)?;
            }
            Ok(())
        }
        kind => Err(unsupported(format!("writing a {kind} into the prompt"))),
    }
}

/// `str(value)`: the text of a string, a number, a boolean or none as Python writes it, nothing
/// for an undefined value, and for lists and mappings what Python's `repr` writes.
pub(super) fn text_of(value: &Value) -> Result<Cow<'_, str>, Error> {
    Ok(match value.kind() {
        ValueKind::String => Cow::Borrowed(value.as_str().unwrap_or_default()),
        ValueKind::Undefined => Cow::Borrowed(""),
        ValueKind::None => Cow::Borrowed("None"),
        ValueKind::Bool => Cow::Borrowed(if value.is_true() { "True" } else { "False" }),
        ValueKind::Number => Cow::Owned(number_text(value, float_repr)?),
        _ => {
            let mut text = String::new();
            write_repr(&mut text, value)?;
            Cow::Owned(text)
        }
    })
}

/// A whole number in decimal, and any other as `float` writes it.
fn number_text(value: &Value, float: fn(f64) -> String) -> Result<String, Error> {
    if value.is_integer() {
        return Ok(value.to_string());
    }
    f64::try_from(value.clone()).map(float).map_err(|_| unsupported("a number out of range"))
}

/// Python's `repr(value)`.
fn write_repr(out: &mut String, value: &Value) -> Result<(), Error> {
    budget::visit()?;
    let from = out.len();
    match value.kind() {
        ValueKind::Undefined => out.push_str("Undefined"),
        ValueKind::String => {
            let text = value.as_str().unwrap_or_default();
            budget::bytes(text.len() + 3 * text.bytes().filter(|b| *b < 0x20).count())?;
            let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
            out.push(quote);
            for c in text.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => out.extend(['\\', c]),
                    c if u32::from(c) < 0x20 || c == '\x7f' => {
                        // Writing to a string does not fail.
                        let _ = write!(out, "\\x{:02x}", u32::from(c));
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            return Ok(());
        }
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, item) in value.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_repr(out, &item)?;
            }
            out.push(']');
            return budget::bytes(2);
        }
        ValueKind::Map => {
            out.push('{');
            let pairs = value.as_object().and_then(|object| object.try_iter_pairs());
            for (i, (key, item)) in pairs.into_iter().flatten().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_repr(out, &key)?;
                out.push_str(": ");
                write_repr(out, &item)?;
            }
            out.push('}');
            return budget::bytes(4);
        }
        ValueKind::None | ValueKind::Bool | ValueKind::Number => out.push_str(&text_of(value)?),
        kind => return Err(unsupported(format!("turning a {kind} into a string"))),
    }
    budget::bytes(out.len() - from)
}

/// How `tojson` writes: the arguments of Python's `json.dumps` that templates give.
pub(super) struct JsonStyle {
    pub(super) ensure_ascii: bool,
    pub(super) indent: Option<usize>,
    pub(super) between_items: Cow<'static, str>,
    pub(super) behind_key: Cow<'static, str>,
    pub(super) sort_keys: bool,
}

impl JsonStyle {
    /// The JSON of `value`.
    pub(super) fn text(&self, value: &Value) -> Result<String, Error> {
        let mut out = String::new();
        self.write(&mut out, value, 0)?;
        Ok(out)
    }

    fn string(&self, out: &mut String, text: &str) -> Result<(), Error> {
        // An escape is five bytes longer than what it stands for, or three times as long.
        budget::bytes(text.len() + 2 + 5 * text.bytes().filter(|b| *b < 0x20).count())?;
        if !self.ensure_ascii || text.is_ascii() {
            write_string(out, text);
            return Ok(());
        }
        budget::bytes(2 * text.len())?;
        let mut whole = String::new();
        write_string(&mut whole, text);
        for c in whole.chars() {
            // A private-use character stays itself: the conversation's encoder marks places of
            // the text with one and takes it out again.
            if c.is_ascii() || ('\u{e000}'..='\u{f8ff}').contains(&c) {
                out.push(c);
            } else {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    // Writing to a string does not fail.
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
        Ok(())
    }

    /// A new line at the depth `depth`, if the style has lines.
    fn line(&self, out: &mut String, depth: usize) -> Result<(), Error> {
        if let Some(indent) = self.indent {
            let width = indent.saturating_mul(depth);
            budget::bytes(width.saturating_add(1))?;
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', width));
        }
        Ok(())
    }

    fn write(&self, out: &mut String, value: &Value, depth: usize) -> Result<(), Error> {
        budget::visit()?;
        match value.kind() {
            ValueKind::Undefined | ValueKind::None => out.push_str("null"),
            ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
            ValueKind::Number => out.push_str(&number_text(value, float_json)?),
            ValueKind::String => return self.string(out, value.as_str().unwrap_or_default()),
            ValueKind::Seq | ValueKind::Iterable => {
                out.push('[');
                let mut any = false;
                for item in value.try_iter()? {
                    if any {
                        budget::bytes(self.between_items.len())?;
                        out.push_str(&self.between_items);
                    }
                    any = true;
                    self.line(out, depth + 1)?;
                    self.write(out, &item, depth + 1)?;
                }
                if any {
                    self.line(out, depth)?;
                }
                out.push(']');
            }
            ValueKind::Map => {
                out.push('{');
                let mut any = false;
                let mut member = |(key, item): (Value, Value)| {
                    let name = key.as_str().ok_or_else(|| {
                        unsupported("a mapping with keys that are not strings in tojson")
                    })?;
                    if any {
                        budget::bytes(self.between_items.len())?;
                        out.push_str(&self.between_items);
                    }
                    any = true;
                    self.line(out, depth + 1)?;
                    self.string(out, name)?;
                    budget::bytes(self.behind_key.len())?;
                    out.push_str(&self.behind_key);
                    self.write(out, &item, depth + 1)
                };
                let pairs = value.as_object().and_then(|object| object.try_iter_pairs());
                let mut pairs = pairs.into_iter().flatten();
                if self.sort_keys {
                    budget::items(value.len().unwrap_or(0).saturating_mul(2))?;
                    let mut pairs: Vec<(Value, Value)> = pairs.collect();
                    budget::sort(pairs.iter().map(|(key, _)| key))?;
                    pairs.sort_by(|(a, _), (b, _)| a.as_str().cmp(&b.as_str()));
                    pairs.into_iter().try_for_each(&mut member)?;
                } else {
                    pairs.try_for_each(&mut member)?;
                }
                if any {
                    self.line(out, depth)?;
                }
                out.push('}');
            }
            kind => return Err(unsupported(format!("tojson of a {kind}"))),
        }
        // Brackets, words and numbers.
        budget::bytes(8)
    }
}
