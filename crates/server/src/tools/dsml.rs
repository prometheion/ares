//! The calls of tools in DeepSeek-V4.1's DSML form, as a stream.
//!
//! The block of calls is opened by a tag (`DsmlFormat::calls_open`), holds one
//! call per invoke, and every argument names its key and its type in a
//! `string` attribute: `true` means the value is text as it is, `false` means
//! it is JSON as the model wrote it. The pieces come from the model's own
//! template ([`crate::tools`]) and nothing is known by the name of the model.

use ares_api::DsmlFormat;

use super::split::{JsonScan, JsonValueTags, Part, scan_json_value};
use crate::sorter::{is_space, partial_suffix};

/// Sorts the DSML text of a reply into content and calls as it comes.
#[derive(Debug, Clone)]
pub(crate) struct DsmlSplitter {
    format: DsmlFormat,
    parallel: bool,
    id: String,
    state: State,
    buffer: String,
    calls: usize,
    arguments: usize,
    finished: bool,
    unread: usize,
    layout: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Content, until the tag that opens a block of calls.
    Text,
    /// After that tag: white space, then the first call, or not a call.
    AfterTrigger,
    /// Between the opening of a call and its name's close.
    Name,
    /// Between arguments: the next one, or the close of the call.
    Args,
    /// In a text value; `open` once its leading quote is out.
    String { open: bool },
    /// In a JSON value as the model writes it: where inside a string the text
    /// is.
    Json { in_string: bool, escaped: bool },
    /// After a call: another call of the block, or the close of the block.
    AfterCall,
}

fn quoted(text: &str) -> String {
    serde_json::to_string(text).expect("a string is JSON")
}

fn escaped(text: &str) -> String {
    let quoted = quoted(text);
    quoted[1..quoted.len() - 1].to_owned()
}

impl DsmlSplitter {
    pub fn new(format: DsmlFormat, parallel: bool, id: String) -> Self {
        Self {
            format,
            parallel,
            id,
            state: State::Text,
            buffer: String::new(),
            calls: 0,
            arguments: 0,
            finished: false,
            unread: 0,
            layout: String::new(),
        }
    }

    pub fn with_id(&self, id: String) -> Self {
        Self { id, ..self.clone() }
    }

    pub fn unread(&self) -> usize {
        self.unread
    }

    pub fn push(&mut self, text: &str) -> Vec<Part> {
        self.buffer.push_str(text);
        self.sort()
    }

    pub fn finish(&mut self) -> Vec<Part> {
        self.finished = true;
        let parts = self.sort();
        if self.state != State::Text {
            self.unread += 1;
        }
        parts
    }

    fn sort(&mut self) -> Vec<Part> {
        let mut parts = Vec::new();
        while self.step(&mut parts) {}
        parts
    }

    fn content(parts: &mut Vec<Part>, text: &str) {
        if text.is_empty() {
            return;
        }
        match parts.last_mut() {
            Some(Part::Content(last)) => last.push_str(text),
            _ => parts.push(Part::Content(text.to_owned())),
        }
    }

    fn fragment(&self, parts: &mut Vec<Part>, json: &str) {
        if json.is_empty() {
            return;
        }
        let index = self.calls - 1;
        match parts.last_mut() {
            Some(Part::Arguments { index: last, json: text }) if *last == index => {
                text.push_str(json);
            }
            _ => parts.push(Part::Arguments { index, json: json.to_owned() }),
        }
    }

    fn step(&mut self, parts: &mut Vec<Part>) -> bool {
        match self.state {
            State::Text => self.text(parts),
            State::AfterTrigger => self.after_trigger(parts),
            State::Name => self.name(parts),
            State::Args => self.args(parts),
            State::String { open } => self.string(parts, open),
            State::Json { in_string, escaped } => self.json(parts, in_string, escaped),
            State::AfterCall => self.after_call(parts),
        }
    }

    /// Whether the buffer starts with `piece`: `None` when it is the start of
    /// `piece` and too short to tell.
    fn starts_with(&self, piece: &str) -> Option<bool> {
        if self.buffer.starts_with(piece) {
            Some(true)
        } else if piece.starts_with(self.buffer.as_str()) {
            None
        } else {
            Some(false)
        }
    }

    fn wait(&mut self) -> bool {
        if self.finished {
            self.buffer.clear();
        }
        false
    }

    fn text(&mut self, parts: &mut Vec<Part>) -> bool {
        if !self.parallel && self.calls > 0 {
            return self.after_the_call(parts);
        }
        let trigger = self.format.calls_open.clone();
        if let Some(at) = self.buffer.find(&trigger) {
            let text = self.buffer[..at].trim_end_matches(is_space);
            self.layout = self.buffer[text.len()..at].to_owned();
            Self::content(parts, text);
            self.buffer.drain(..at + trigger.len());
            self.state = State::AfterTrigger;
            return true;
        }
        if self.finished {
            let rest = std::mem::take(&mut self.buffer);
            if !(self.calls > 0 && rest.chars().all(is_space)) {
                Self::content(parts, &rest);
            }
            return false;
        }
        let held = partial_suffix(&self.buffer, &trigger);
        let text = &self.buffer[..self.buffer.len() - held];
        let ready = text.trim_end_matches(is_space).len();
        Self::content(parts, &self.buffer[..ready]);
        self.buffer.drain(..ready);
        false
    }

    fn after_trigger(&mut self, parts: &mut Vec<Part>) -> bool {
        let blank = self.buffer.len() - self.buffer.trim_start_matches(is_space).len();
        let open = self.format.invoke_open.clone();
        if self.buffer[blank..].starts_with(&open) {
            self.buffer.drain(..blank + open.len());
            self.layout.clear();
            self.state = State::Name;
            return true;
        }
        if open.starts_with(&self.buffer[blank..]) {
            if !self.finished {
                return false;
            }
            // The end cut the opening of the call: no call, no markup as content.
            self.buffer.clear();
            self.layout.clear();
            return false;
        }
        self.unread += 1;
        Self::content(parts, &std::mem::take(&mut self.layout));
        Self::content(parts, &self.format.calls_open);
        self.state = State::Text;
        true
    }

    fn name(&mut self, parts: &mut Vec<Part>) -> bool {
        let close = self.format.name_close.clone();
        let Some(at) = self.buffer.find(&close) else {
            return self.wait();
        };
        let name = self.buffer[..at].to_owned();
        self.buffer.drain(..at + close.len());
        let index = self.calls;
        self.calls += 1;
        self.arguments = 0;
        parts.push(Part::Call { index, id: format!("{}{index}", self.id), name });
        self.fragment(parts, "{");
        self.state = State::Args;
        true
    }

    fn args(&mut self, parts: &mut Vec<Part>) -> bool {
        let blank = self.buffer.len() - self.buffer.trim_start_matches(is_space).len();
        self.buffer.drain(..blank);
        let close = self.format.invoke_close.clone();
        let open = self.format.param_open.clone();
        match (self.starts_with(&close), self.starts_with(&open)) {
            (Some(true), _) => {
                self.buffer.drain(..close.len());
                self.fragment(parts, "}");
                self.state = State::AfterCall;
                true
            }
            (_, Some(true)) => {
                let key_close = self.format.key_close.clone();
                let after_open = &self.buffer[open.len()..];
                let Some(key_at) = after_open.find(&key_close) else {
                    return self.wait();
                };
                let key = &after_open[..key_at];
                let attr_start = open.len() + key_at + key_close.len();
                let string_attr = format!("{}{}", self.format.string_value, self.format.value_open);
                let json_attr = format!("{}{}", self.format.json_value, self.format.value_open);
                let attr_rest = &self.buffer[attr_start..];
                let (is_string, attr_len) = if attr_rest.starts_with(&string_attr) {
                    (true, string_attr.len())
                } else if attr_rest.starts_with(&json_attr) {
                    (false, json_attr.len())
                } else if string_attr.starts_with(attr_rest) || json_attr.starts_with(attr_rest) {
                    return self.wait();
                } else {
                    self.fragment(parts, "}");
                    self.state = State::Text;
                    return true;
                };
                if key.is_empty() || key.contains('"') || key.chars().any(char::is_control) {
                    self.fragment(parts, "}");
                    self.state = State::Text;
                    return true;
                }
                let key = key.to_owned();
                self.buffer.drain(..attr_start + attr_len);
                let separator = if self.arguments > 0 { "," } else { "" };
                self.arguments += 1;
                self.fragment(parts, &format!("{separator}{}:", quoted(&key)));
                self.state = if is_string {
                    State::String { open: false }
                } else {
                    State::Json { in_string: false, escaped: false }
                };
                true
            }
            (Some(false), Some(false)) => {
                self.fragment(parts, "}");
                self.state = State::Text;
                true
            }
            _ => self.wait(),
        }
    }

    /// The value up to the tag that closes it, as far as it has come: the
    /// text that is ready and whether the tag was reached.
    fn value(&mut self) -> (String, bool) {
        let close = self.format.param_close.clone();
        if let Some(at) = self.buffer.find(&close) {
            let text = self.buffer[..at].to_owned();
            self.buffer.drain(..at + close.len());
            return (text, true);
        }
        let held = partial_suffix(&self.buffer, &close);
        let ready = self.buffer.len() - held;
        let text = self.buffer[..ready].to_owned();
        self.buffer.drain(..ready);
        if self.finished {
            self.buffer.clear();
        }
        (text, false)
    }

    fn string(&mut self, parts: &mut Vec<Part>, open: bool) -> bool {
        let (text, closed) = self.value();
        let mut json = String::new();
        if !open && (closed || !text.is_empty()) {
            json.push('"');
        }
        json.push_str(&escaped(&text));
        if closed {
            json.push('"');
        }
        self.fragment(parts, &json);
        self.state =
            if closed { State::Args } else { State::String { open: open || !text.is_empty() } };
        closed
    }

    /// The JSON value up to its closing tag, by [`scan_json_value`].
    fn json(&mut self, parts: &mut Vec<Part>, in_string: bool, escaped: bool) -> bool {
        let tags = JsonValueTags {
            closing: &self.format.param_close,
            next: &self.format.param_open,
            call_close: &self.format.invoke_close,
        };
        let scan = scan_json_value(&self.buffer, &tags, in_string, escaped, self.finished);
        match scan {
            JsonScan::End { value_end, after } => {
                let text = self.buffer[..value_end].to_owned();
                self.fragment(parts, &text);
                self.buffer.drain(..after);
                self.state = State::Args;
                true
            }
            JsonScan::More { value_end, in_string, escaped } => {
                let text = self.buffer[..value_end].to_owned();
                self.fragment(parts, &text);
                self.buffer.drain(..value_end);
                if self.finished {
                    self.buffer.clear();
                }
                self.state = State::Json { in_string, escaped };
                false
            }
        }
    }

    fn after_call(&mut self, _parts: &mut Vec<Part>) -> bool {
        let blank = self.buffer.len() - self.buffer.trim_start_matches(is_space).len();
        self.buffer.drain(..blank);
        let close = self.format.calls_close.clone();
        let open = self.format.invoke_open.clone();
        if self.buffer.starts_with(&close) {
            self.buffer.drain(..close.len());
            self.state = State::Text;
            return true;
        }
        if self.buffer.starts_with(&open) {
            if !self.parallel && self.calls > 0 {
                self.state = State::Text;
                return true;
            }
            self.buffer.drain(..open.len());
            self.arguments = 0;
            self.state = State::Name;
            return true;
        }
        if close.starts_with(&self.buffer) || open.starts_with(&self.buffer) {
            if !self.finished {
                return false;
            }
            // The end cut the closing tag of the block or the opening of the
            // next call: the markup is dropped, the calls so far stay.
            self.buffer.clear();
            self.state = State::Text;
            return false;
        }
        self.state = State::Text;
        true
    }

    fn after_the_call(&mut self, parts: &mut Vec<Part>) -> bool {
        let ready = if self.finished && self.buffer.chars().all(is_space) {
            self.buffer.clear();
            0
        } else if self.finished {
            self.buffer.len()
        } else {
            self.buffer.trim_end_matches(is_space).len()
        };
        Self::content(parts, &self.buffer[..ready]);
        self.buffer.drain(..ready);
        false
    }
}
