//! The calls of tools in the text of a reply.
//!
//! [`CallSplitter`] takes the answer of a reply as it comes (what the
//! reasoning's splitter calls content) and sorts it into content and calls,
//! by the format the model's chat template writes calls in. The arguments of
//! a call go out as fragments of one JSON object, as OpenAI streams them: a
//! string of the format is written as a JSON string, any other value as the
//! JSON the model wrote.
//!
//! Text that may still turn out to be markup is held back until the next
//! piece decides it, so the pieces of a stream are the same text however the
//! tokens cut it, and no markup reaches the content. The white space between
//! the content and a call, and at the end of a reply that has calls, is the
//! template's layout and belongs to neither.
//!
//! The first marker of a call in the text starts the calls, wherever it
//! stands: that is where the rule of the request binds the reply, in the
//! answer and inside the reasoning alike. The reasoning's splitter ends the
//! reasoning there and passes the marker on (see `Splitter::ends_at`); a
//! reply that is returned raw has its reasoning in the content, and its
//! calls are read the same way.
//!
//! A reply that is held to the grammar of calls has no other shape than the
//! one read here. Text that does not continue a call the way the format says
//! (from an engine that did not hold it) ends the call and is content.
//!
//! Where no rule binds the reply, a model may drift from the format: a call
//! without its marker is read back when it is a call of a tool of the request
//! (see `recover`). Its text is held back from where it may begin until it is
//! decided, and it comes out whole, a call or content. It is decided as soon
//! as the text can no longer be a call, not only at its closing tag.
//!
//! A request that allows one call (`parallel_tool_calls: false`) gets one:
//! what follows the first call, a call or not, is content.

use std::collections::HashMap;
use std::sync::Arc;

use ares_api::{Json, ToolFormat};
use ares_grammar::calls::ValueTypes;

use super::dsml::DsmlSplitter;
use super::recover::{Drift, JsonDrift, Opening};
use crate::sorter::{is_space, partial_suffix};

/// What a splitter found in a piece of the answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Part {
    Content(String),
    /// A call begins: its place among the calls of the reply, its id and the
    /// name of the tool.
    Call {
        index: usize,
        id: String,
        name: String,
    },
    /// The next fragment of the arguments of the call `index`.
    Arguments {
        index: usize,
        json: String,
    },
}

/// Sorts the answer of a reply into content and calls as it comes.
#[derive(Debug, Clone)]
pub(crate) struct CallSplitter {
    format: ToolFormat,
    /// The schema of the arguments of each tool, by its name: one map for the splitters of
    /// every completion of a request, which can be large (#401).
    tools: Arc<HashMap<String, Json>>,
    /// Whether a reply may have more than one call.
    parallel: bool,
    /// What the ids of the calls start with.
    id: String,
    state: State,
    /// Text that has come and has not been sorted.
    buffer: String,
    /// How many calls have begun.
    calls: usize,
    /// The white space that stood before the trigger of the call being read.
    layout: String,
    /// The schema of the tool being called.
    schema: Option<Json>,
    /// How many arguments the call has so far.
    arguments: usize,
    finished: bool,
    /// The form of a call that has drifted from the format, if the format
    /// has one.
    drift: Option<Drift>,
    /// The same for the form with one JSON object.
    json_drift: Option<JsonDrift>,
    /// The text of the opening and the name of a drifted call being read,
    /// and the name.
    drifted: (String, String),
    /// How many times the model opened a call that was not read as one.
    unread: usize,
    /// Whether the text held as calls of the JSON form began in a code fence.
    fenced: bool,
    /// Whether a request that allows one call met several in a row without
    /// their markers: the rest of the reply is read for none.
    json_off: bool,
    /// Whether text other than white space has gone out as content.
    spoke: bool,
    /// Whether text other than white space and the code fence came before
    /// the object held as a call of the JSON form: then it is not read as one.
    led: bool,
    /// The splitter of the DSML form, when the model writes calls in it.
    dsml: Option<DsmlSplitter>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Content, until the trigger.
    Text,
    /// After the trigger: the rest of the opening and the name.
    Name,
    /// Between arguments: the next one, or the end of the call.
    Arguments,
    /// In a value that is written as a JSON string; `open` once its opening
    /// quote is out.
    String { open: bool },
    /// In a value that is JSON as the model writes it: where inside a string
    /// the text is.
    Json { in_string: bool, escaped: bool },
    /// In a value that is a string or JSON: it is read whole, then told.
    Either(ValueTypes),
    /// In a call that drifted from the format, of the tool of this name: it
    /// is read whole, then told.
    Drifted,
    /// In text that may be calls of the form with one JSON object, written
    /// without their marker: it is held from the first brace and decided
    /// whole, calls or content.
    JsonDrifted,
    /// In the arguments of a call whose format writes them as one JSON
    /// object: `depth` is how many brackets are open (none before the
    /// object starts), `in_string` and `escaped` where the last text ended.
    Object { depth: u32, in_string: bool, escaped: bool },
    /// After that object: the end of the call.
    ObjectEnd,
}

/// `text` as the inside of a JSON string.
fn escaped(text: &str) -> String {
    let quoted = quoted(text);
    quoted[1..quoted.len() - 1].to_owned()
}

/// `text` as a JSON string.
fn quoted(text: &str) -> String {
    serde_json::to_string(text).expect("a string is JSON")
}

impl CallSplitter {
    /// A splitter for replies that may call `tools` (the name and the schema
    /// of the arguments of each). `id` is what the ids of the calls start
    /// with; `parallel` says whether a reply may have more than one call.
    pub fn new(
        format: ToolFormat,
        tools: HashMap<String, Json>,
        parallel: bool,
        id: String,
    ) -> Self {
        let dsml =
            format.dsml.clone().map(|format| DsmlSplitter::new(format, parallel, id.clone()));
        Self {
            drift: Drift::of(&format),
            json_drift: JsonDrift::of(&format),
            drifted: (String::new(), String::new()),
            format,
            tools: Arc::new(tools),
            parallel,
            id,
            state: State::Text,
            buffer: String::new(),
            calls: 0,
            layout: String::new(),
            schema: None,
            arguments: 0,
            finished: false,
            unread: 0,
            fenced: false,
            json_off: false,
            spoke: false,
            led: false,
            dsml,
        }
    }

    /// The same splitter for another reply, whose calls have ids that start
    /// with `id`.
    pub fn with_id(&self, id: String) -> Self {
        let mut next = Self { id: id.clone(), ..self.clone() };
        if let Some(dsml) = &self.dsml {
            next.dsml = Some(dsml.with_id(id));
        }
        next
    }

    /// Whether `other` reads the same schemas, not a copy of them.
    #[cfg(test)]
    pub(crate) fn shares_tools_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.tools, &other.tools)
    }

    /// The marker that opens a call.
    pub fn trigger(&self) -> &str {
        self.format.trigger()
    }

    /// How many calls the model wrote that were not read as calls so far: a
    /// marker that no call followed, the opening of a call of a tool the
    /// request does not offer, a drifted call that failed its schema, and a
    /// call the end of the reply cut.
    pub fn unread(&self) -> usize {
        self.dsml.as_ref().map_or(self.unread, DsmlSplitter::unread)
    }

    /// Takes the next piece of the answer.
    pub fn push(&mut self, text: &str) -> Vec<Part> {
        if let Some(dsml) = &mut self.dsml {
            return dsml.push(text);
        }
        self.buffer.push_str(text);
        self.sort()
    }

    /// Takes the end of the answer: what was held back is sorted as it is. A
    /// call that the end cuts stays as far as it came.
    pub fn finish(&mut self) -> Vec<Part> {
        if let Some(dsml) = &mut self.dsml {
            return dsml.finish();
        }
        self.finished = true;
        let parts = self.sort();
        if !matches!(self.state, State::Text | State::ObjectEnd) {
            self.unread += 1;
        }
        parts
    }

    fn sort(&mut self) -> Vec<Part> {
        let mut parts = Vec::new();
        while self.step(&mut parts) {}
        self.spoke |= Self::spoken(&parts);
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

    /// Whether `parts` has content that is not white space.
    fn spoken(parts: &[Part]) -> bool {
        parts.iter().any(|part| matches!(part, Part::Content(text) if !text.chars().all(is_space)))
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

    /// Sorts what the buffer allows. False when more text is needed, or all
    /// is done.
    fn step(&mut self, parts: &mut Vec<Part>) -> bool {
        match self.state {
            State::Text => self.text(parts),
            State::Name => self.name(parts),
            State::Arguments => self.arguments(parts),
            State::String { open } => self.string(parts, open),
            State::Json { in_string, escaped } => self.json(parts, in_string, escaped),
            State::Either(kinds) => self.either(parts, kinds),
            State::Drifted => self.drifted(parts),
            State::JsonDrifted => self.json_drifted(parts),
            State::Object { depth, in_string, escaped } => {
                self.object(parts, depth, in_string, escaped)
            }
            State::ObjectEnd => self.object_end(),
        }
    }

    fn text(&mut self, parts: &mut Vec<Part>) -> bool {
        if !self.parallel && self.calls > 0 {
            return self.after_the_call(parts);
        }
        let trigger = self.format.trigger();
        let opener = self.drift.as_ref().map(|drift| drift.opener.clone());
        let drift_at = opener.as_deref().and_then(|opener| self.buffer.find(opener));
        let trigger_at = self.buffer.find(trigger);
        if let (Some(at), Some(opener)) = (drift_at, &opener)
            && trigger_at.is_none_or(|trigger_at| at < trigger_at)
        {
            return self.drift_opened(parts, at, opener);
        }
        let json_at = self.json_opening();
        if let Some(at) = json_at
            && trigger_at.is_none_or(|trigger_at| at < trigger_at)
        {
            return self.json_opened(parts, at);
        }
        if let Some(at) = trigger_at {
            // The white space before a call is the template's.
            let text = self.buffer[..at].trim_end_matches(is_space);
            self.layout = self.buffer[text.len()..at].to_owned();
            Self::content(parts, text);
            self.buffer.drain(..at + trigger.len());
            self.state = State::Name;
            return true;
        }
        if self.finished {
            // After a call nothing but its layout follows.
            let rest = std::mem::take(&mut self.buffer);
            if !(self.calls > 0 && rest.chars().all(is_space)) {
                Self::content(parts, &rest);
            }
            return false;
        }
        // The end may be the start of the trigger, or of a drifted call,
        // after white space that would then be the layout before a call.
        let held = partial_suffix(&self.buffer, trigger)
            .max(opener.as_deref().map_or(0, |opener| partial_suffix(&self.buffer, opener)))
            .max(self.fence_tail());
        let text = &self.buffer[..self.buffer.len() - held];
        let ready = text.trim_end_matches(is_space).len();
        Self::content(parts, &self.buffer[..ready]);
        self.buffer.drain(..ready);
        false
    }

    /// How much of the end of the buffer may be the code fence a call of the
    /// JSON form written without its marker stands in (` ```json `, and the
    /// white space after it): held back until the brace of the object shows
    /// whether it is one.
    fn fence_tail(&self) -> usize {
        if self.json_drift.is_none() || self.calls > 0 || self.json_off {
            return 0;
        }
        let Some(at) = self.buffer.rfind("```") else {
            return partial_suffix(&self.buffer, "```");
        };
        let rest = &self.buffer[at + 3..];
        let core = rest.trim_end_matches(is_space);
        let blank_after = core.len() < rest.len();
        let fits = "json".starts_with(core) && (!blank_after || core.is_empty() || core == "json");
        if fits { self.buffer.len() - at } else { 0 }
    }

    /// Where a call of the JSON form written without its marker may begin in
    /// the buffer: the first brace that opens an object with the key of the
    /// name and the name of a tool (or may still become that), when no call
    /// has come yet.
    fn json_opening(&self) -> Option<usize> {
        let drift = self.json_drift.as_ref().filter(|_| self.calls == 0 && !self.json_off)?;
        self.buffer.match_indices('{').find_map(|(at, _)| match drift.opening(&self.buffer[at..]) {
            Opening::Call(name) if self.tools.contains_key(&name) => Some(at),
            Opening::Maybe => Some(at),
            Opening::Call(_) | Opening::No => None,
        })
    }

    /// An object that may be a call stands at `at` of the buffer: the text
    /// before it, but for the white space and the code fence a call is written
    /// in, goes out, and the rest is held until it is decided.
    fn json_opened(&mut self, parts: &mut Vec<Part>, at: usize) -> bool {
        let before = &self.buffer[..at];
        let fence = before.trim_end_matches(is_space);
        let fence = fence.strip_suffix("json").unwrap_or(fence);
        let fenced = fence.ends_with("```");
        let text = if fenced { &fence[..fence.len() - 3] } else { before };
        let text = text.trim_end_matches(is_space);
        // A model that explains first and then writes an object may be
        // showing what a call looks like: only a reply that begins with the
        // call is read as one.
        self.led = !text.is_empty() || self.spoke || Self::spoken(parts);
        self.layout = self.buffer[text.len()..at].to_owned();
        Self::content(parts, text);
        self.buffer.drain(..at);
        self.state = State::JsonDrifted;
        // The fence that opened the object is only a fence when it closes too.
        self.fenced = fenced;
        true
    }

    /// Calls of the JSON form without their marker, as far as the text is
    /// one: every object an acceptable call, with nothing between them and
    /// after the last but white space and the fence that closes the one that
    /// opened. Held until the reply ends when it is; content as soon as it is
    /// not.
    fn json_drifted(&mut self, parts: &mut Vec<Part>) -> bool {
        match self.judge_json() {
            Judged::Wait => false,
            Judged::Calls(calls) => {
                for (name, arguments) in calls {
                    let index = self.calls;
                    self.calls += 1;
                    parts.push(Part::Call { index, id: format!("{}{index}", self.id), name });
                    self.fragment(parts, &serde_json::to_string(&arguments).expect("JSON"));
                }
                self.layout.clear();
                self.buffer.clear();
                self.state = State::Text;
                false
            }
            judged @ (Judged::Text | Judged::Several) => {
                // Not calls: the brace is content, and what follows it is read
                // again, as it may hold the marker of a call or the next
                // brace; for a request that allows one call, only the marker.
                // Text that only began like a call (a brace and a key) is no call
                // the model failed to write.
                let drift = self.json_drift.as_ref().expect("a drifted call has a form");
                let looked = matches!(drift.opening(&self.buffer),
                    Opening::Call(name) if self.tools.contains_key(&name));
                self.unread += usize::from(looked);
                self.json_off |= matches!(judged, Judged::Several);
                Self::content(parts, &std::mem::take(&mut self.layout));
                Self::content(parts, "{");
                self.buffer.drain(..1);
                self.state = State::Text;
                true
            }
        }
    }

    /// What the text held from the first brace comes to.
    fn judge_json(&self) -> Judged {
        let drift = self.json_drift.as_ref().expect("a drifted call has a form");
        // The end of the text decides what is not yet decided.
        let undecided = if self.finished { Judged::Text } else { Judged::Wait };
        if self.led {
            // Text, but a call that was begun is counted as one not read,
            // which needs its name.
            return match drift.opening(&self.buffer) {
                Opening::Maybe => undecided,
                Opening::Call(_) | Opening::No => Judged::Text,
            };
        }
        let mut calls = Vec::new();
        let (mut at, mut fence_closed) = (0, false);
        loop {
            let rest = &self.buffer[at..];
            let trimmed = rest.trim_start_matches(is_space);
            at += rest.len() - trimmed.len();
            if trimmed.is_empty() {
                let done = !calls.is_empty() && (!self.fenced || fence_closed);
                return match (self.finished, done) {
                    (false, _) => Judged::Wait,
                    (true, true) if self.parallel || calls.len() == 1 => Judged::Calls(calls),
                    (true, true) => Judged::Several,
                    (true, false) => Judged::Text,
                };
            }
            if trimmed.starts_with('{') && !fence_closed {
                match drift.opening(trimmed) {
                    Opening::Call(name) if self.tools.contains_key(&name) => {}
                    Opening::Maybe => return undecided,
                    Opening::Call(_) | Opening::No => return Judged::Text,
                }
                let Some(len) = JsonDrift::object_end(trimmed) else { return undecided };
                match drift.call(&self.tools, &trimmed[..len]) {
                    Some(call) => calls.push(call),
                    None => return Judged::Text,
                }
                at += len;
            } else if self.fenced && !calls.is_empty() && !fence_closed {
                if trimmed.starts_with("```") {
                    at += 3;
                    fence_closed = true;
                } else if "```".starts_with(trimmed) {
                    return undecided;
                } else {
                    return Judged::Text;
                }
            } else {
                return Judged::Text;
            }
        }
    }

    /// The text after the one call a reply may have: content, but for the
    /// white space at its end, which is the layout after the call.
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

    /// The opener of a drifted call stands at `at` of the buffer: the call is
    /// read when the name is a tool's, and the opener is content otherwise.
    fn drift_opened(&mut self, parts: &mut Vec<Part>, at: usize, opener: &str) -> bool {
        let drift = self.drift.as_ref().expect("a drifted call has a form");
        let name = drift.name(&self.buffer[at + opener.len()..], self.finished);
        let text = self.buffer[..at].trim_end_matches(is_space);
        match name {
            None => {
                // Not decided yet: the text before it goes out, the white
                // space that may be its layout and the call wait.
                let ready = text.len();
                Self::content(parts, &self.buffer[..ready]);
                self.buffer.drain(..ready);
                false
            }
            Some(Some((name, len)))
                if self.tools.contains_key(&name) && (self.parallel || self.calls == 0) =>
            {
                self.layout = self.buffer[text.len()..at].to_owned();
                Self::content(parts, text);
                let end = at + opener.len() + len;
                self.schema = self.tools.get(&name).cloned();
                self.drifted = (self.buffer[at..end].to_owned(), name);
                self.buffer.drain(..end);
                self.state = State::Drifted;
                true
            }
            Some(_) => {
                // Not a call: the opener is text, and so is what follows.
                self.unread += 1;
                let end = at + opener.len();
                Self::content(parts, &self.buffer[..end]);
                self.buffer.drain(..end);
                true
            }
        }
    }

    /// A drifted call, read whole when its end is known: a call of the tool
    /// when its arguments are the tool's, and content otherwise; content as
    /// soon as the text so far can be no call of the tool.
    fn drifted(&mut self, parts: &mut Vec<Part>) -> bool {
        let drift = self.drift.as_ref().expect("a drifted call has a form");
        let schema = self.schema.clone().unwrap_or(Json::Object(Vec::new()));
        let call = match drift.end(&self.buffer, self.finished) {
            Some((body, end, cut)) => {
                drift.arguments(&schema, &self.buffer[..body], cut).map(|a| (a, end))
            }
            None if drift.may_be_arguments(&schema, &self.buffer) => return false,
            None => None,
        };
        let (head, name) = std::mem::take(&mut self.drifted);
        match call {
            Some((arguments, end)) => {
                let index = self.calls;
                self.calls += 1;
                parts.push(Part::Call { index, id: format!("{}{index}", self.id), name });
                self.fragment(parts, &serde_json::to_string(&arguments).expect("JSON"));
                self.layout.clear();
                self.buffer.drain(..end);
            }
            None => {
                // Not a call after all: its text is content, and what follows
                // its opening is read again.
                self.unread += 1;
                Self::content(parts, &std::mem::take(&mut self.layout));
                Self::content(parts, &head);
            }
        }
        self.state = State::Text;
        true
    }

    /// The buffer is not a call after all: `seen`, the markup read so far, is
    /// content with the white space before it, and so is what follows.
    fn not_a_call(&mut self, parts: &mut Vec<Part>, seen: &str) -> bool {
        self.unread += 1;
        Self::content(parts, &std::mem::take(&mut self.layout));
        Self::content(parts, seen);
        self.state = State::Text;
        true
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

    /// More text is needed. At the end of the reply there is none: the end
    /// cut the markup in the buffer, which is dropped.
    fn wait(&mut self) -> bool {
        if self.finished {
            self.buffer.clear();
        }
        false
    }

    /// The tool of the request a call of `name` is for. Where no rule binds the reply a model may
    /// make a namespace up: Muse Glimmer, whose template shows it calls of
    /// `example_tool_name_1.example_function_name_1`, often writes `bash.bash` for `bash` at the
    /// start of a conversation, and `bash.exec` or `functions.bash` now and then. So a name that
    /// no tool has is the tool before its first dot, or else the tool behind `functions.`. When
    /// the request has tools in a namespace of the part before the first dot, only `NAME.NAME` is
    /// resolved: anything else there may be a member the request does not have, and never another
    /// tool. The part before the dot is vLLM's rule (`vllm/tool_parsers/muse_tool_parser.py`);
    /// `functions.` is Ares's own, and no other namespace gives way to what stands behind it, since
    /// `todo.write` need not be the tool `write`. Any other name stays as it is, a tool's name with a dot first of all.
    fn offered<'a>(&self, name: &'a str) -> &'a str {
        let known = |name: &str| self.tools.contains_key(name);
        if known(name) {
            return name;
        }
        let Some((first, rest)) = name.split_once('.') else {
            return name;
        };
        let space = &name[..=first.len()];
        let has_members = self.tools.keys().any(|tool| tool.starts_with(space));
        if known(first) && (rest == first || !has_members) {
            first
        } else if first == "functions" && known(rest) && !has_members {
            rest
        } else {
            name
        }
    }

    fn name(&mut self, parts: &mut Vec<Part>) -> bool {
        let open = self.format.after_trigger().to_owned();
        let trigger = self.format.trigger().to_owned();
        match self.starts_with(&open) {
            None => return self.wait(),
            Some(false) => return self.not_a_call(parts, &trigger),
            Some(true) => {}
        }
        let Some(len) = self.buffer[open.len()..].find(&self.format.name_close) else {
            // At the end: the name is cut, and there is no call to return.
            return self.wait();
        };
        let after = open.len() + len + self.format.name_close.len();
        if self.format.json_arguments() {
            // The arguments are an object, or this is no call: the call is
            // returned only once the bracket is there, so that text that is
            // none (`"arguments": null`, a string of JSON) can still stay text.
            match self.buffer[after..].trim_start_matches(is_space).chars().next() {
                None => return self.wait(),
                Some('{') => {}
                Some(_) => {
                    let seen = format!("{trigger}{}", &self.buffer[..after]);
                    self.buffer.drain(..after);
                    return self.not_a_call(parts, &seen);
                }
            }
        }
        let name = self.offered(&self.buffer[open.len()..open.len() + len]).to_owned();
        self.buffer.drain(..after);
        self.schema = self.tools.get(&name).cloned();
        let index = self.calls;
        self.calls += 1;
        self.arguments = 0;
        parts.push(Part::Call { index, id: format!("{}{index}", self.id), name });
        if self.format.json_arguments() {
            self.state = State::Object { depth: 0, in_string: false, escaped: false };
        } else {
            self.fragment(parts, "{");
            self.state = State::Arguments;
        }
        true
    }

    /// The arguments as the model wrote them, up to the bracket that closes
    /// the object: they are JSON already, and go out as they come.
    fn object(
        &mut self,
        parts: &mut Vec<Part>,
        depth: u32,
        in_string: bool,
        escaped: bool,
    ) -> bool {
        let (mut depth, mut in_string, mut escaped) = (depth, in_string, escaped);
        if depth == 0 {
            let blank = self.buffer.len() - self.buffer.trim_start_matches(is_space).len();
            self.buffer.drain(..blank);
        }
        let mut end = None;
        for (at, c) in self.buffer.char_indices() {
            if in_string {
                match (escaped, c) {
                    (true, _) => escaped = false,
                    (false, '\\') => escaped = true,
                    (false, '"') => in_string = false,
                    _ => {}
                }
            } else {
                match c {
                    '"' => in_string = true,
                    '{' | '[' => depth += 1,
                    '}' | ']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            end = Some(at + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        let text: String = self.buffer.drain(..end.unwrap_or(self.buffer.len())).collect();
        self.fragment(parts, &text);
        if end.is_some() {
            self.state = State::ObjectEnd;
            return true;
        }
        self.state = State::Object { depth, in_string, escaped };
        self.wait()
    }

    /// What closes the call after its arguments: the rest of the format's
    /// end. Anything else ends the call all the same, and is content. An
    /// empty end stands for nothing: the call is over at the bracket that
    /// closed its JSON object, without waiting for more text.
    fn object_end(&mut self) -> bool {
        if self.format.call_close.is_empty() {
            // White space here is not the call's: how much of it had come would decide what the
            // content behind the call begins with.
            self.state = State::Text;
            return true;
        }
        match loose_prefix(&self.buffer, &self.format.call_close) {
            Loose::Is(len) => self.buffer.drain(..len).for_each(drop),
            Loose::Not => {}
            Loose::More => return self.wait(),
        }
        self.state = State::Text;
        true
    }

    fn arguments(&mut self, parts: &mut Vec<Part>) -> bool {
        let (open, close) = (self.format.param_open.clone(), self.format.call_close.clone());
        match (self.starts_with(&close), self.starts_with(&open)) {
            (Some(true), _) => {
                self.buffer.drain(..close.len());
                self.fragment(parts, "}");
                self.state = State::Text;
                true
            }
            (_, Some(true)) => {
                let Some(len) = self.buffer[open.len()..].find(&self.format.key_close) else {
                    return self.wait();
                };
                let key = self.buffer[open.len()..open.len() + len].to_owned();
                self.buffer.drain(..open.len() + len + self.format.key_close.len());
                let separator = if self.arguments > 0 { "," } else { "" };
                self.arguments += 1;
                self.fragment(parts, &format!("{separator}{}:", quoted(&key)));
                let kinds = ValueTypes::of(self.schema.as_ref(), &key);
                self.state = if kinds.only_string() {
                    State::String { open: false }
                } else if kinds.has_string() {
                    State::Either(kinds)
                } else {
                    State::Json { in_string: false, escaped: false }
                };
                true
            }
            (Some(false), Some(false)) => {
                // Neither an argument nor the end of the call: the call ends
                // here, and what follows is content.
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
        let close = &self.format.param_close;
        if let Some(at) = self.buffer.find(close.as_str()) {
            let text = self.buffer[..at].to_owned();
            self.buffer.drain(..at + close.len());
            return (text, true);
        }
        // The end of the text may be the start of the tag. At the end of the
        // reply it is taken for that: the limit cut the tag.
        let held = partial_suffix(&self.buffer, close);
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
        self.state = if closed {
            State::Arguments
        } else {
            State::String { open: open || !text.is_empty() }
        };
        closed
    }

    /// The JSON value up to its closing tag, by [`scan_json_value`].
    fn json(&mut self, parts: &mut Vec<Part>, in_string: bool, escaped: bool) -> bool {
        let tags = JsonValueTags {
            closing: &self.format.param_close,
            next: &self.format.param_open,
            call_close: &self.format.call_close,
        };
        let scan = scan_json_value(&self.buffer, &tags, in_string, escaped, self.finished);
        match scan {
            JsonScan::End { value_end, after } => {
                let text = self.buffer[..value_end].to_owned();
                self.fragment(parts, &text);
                self.buffer.drain(..after);
                self.state = State::Arguments;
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

    fn either(&mut self, parts: &mut Vec<Part>, kinds: ValueTypes) -> bool {
        let close = self.format.param_close.clone();
        let Some(at) = self.buffer.find(&close) else {
            if self.finished {
                // Cut inside the value: it cannot be told, and stays a string
                // that does not close.
                let (text, _) = self.value();
                if !text.is_empty() {
                    self.fragment(parts, &format!("\"{}", escaped(&text)));
                }
            }
            return false;
        };
        let text = self.buffer[..at].to_owned();
        self.buffer.drain(..at + close.len());
        // JSON of a kind the schema allows is that value; anything else is
        // the string it is written as.
        let json = match serde_json::from_str::<Json>(&text) {
            Ok(value) if !matches!(value, Json::String(_)) && kinds.allows(&value) => text,
            _ => quoted(&text),
        };
        self.fragment(parts, &json);
        self.state = State::Arguments;
        true
    }
}

/// The tags that say where a JSON argument of a call ends and what follows
/// it: the tag that closes the argument, the tag that opens the next
/// argument and the tag that closes the call.
pub(crate) struct JsonValueTags<'a> {
    pub closing: &'a str,
    pub next: &'a str,
    pub call_close: &'a str,
}

/// What a scan of a JSON value found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JsonScan {
    /// The value ends before the closing tag at `value_end`; the tag and any
    /// white space after it end at `after`.
    End { value_end: usize, after: usize },
    /// No end yet: the value so far is the buffer up to `value_end`, and the
    /// scanner state after it is `in_string` and `escaped`.
    More { value_end: usize, in_string: bool, escaped: bool },
}

/// Scans the start of `buffer` as a JSON value of a call argument, from the
/// state `in_string` and `escaped` and whether the reply has ended.
///
/// Outside a string the closing tag ends the value at any depth. Inside a
/// string it ends the value where what follows it, white space skipped,
/// begins as the form goes on: the next argument's opening tag or the end of
/// the call. Otherwise it is part of the string. A raw line break inside a
/// string is no JSON and counts as outside it. A tag whose following text is
/// not there yet waits, and at the end of the reply ends the value.
pub(crate) fn scan_json_value(
    buffer: &str,
    tags: &JsonValueTags<'_>,
    in_string: bool,
    escaped: bool,
    finished: bool,
) -> JsonScan {
    let (mut in_string, mut escaped) = (in_string, escaped);
    let mut at = 0usize;
    while at < buffer.len() {
        let rest = &buffer[at..];
        let c = rest.chars().next().expect("the rest is not empty");
        if in_string && (c == '\n' || c == '\r') {
            in_string = false;
            escaped = false;
        }
        if !in_string {
            if rest.starts_with(tags.closing) {
                return JsonScan::End { value_end: at, after: at + tags.closing.len() };
            }
            if tags.closing.starts_with(rest) {
                return JsonScan::More { value_end: at, in_string, escaped };
            }
        } else if rest.starts_with(tags.closing) {
            let tag_end = at + tags.closing.len();
            let after_tag = &buffer[tag_end..];
            let space = after_tag.len() - after_tag.trim_start_matches(is_space).len();
            let tail = &after_tag[space..];
            let after = tag_end + space;
            if tail.starts_with(tags.next) || tail.starts_with(tags.call_close) {
                return JsonScan::End { value_end: at, after };
            }
            if tail.is_empty() || tags.next.starts_with(tail) || tags.call_close.starts_with(tail) {
                if finished {
                    return JsonScan::End { value_end: at, after };
                }
                return JsonScan::More { value_end: at, in_string, escaped };
            }
        } else if tags.closing.starts_with(rest) {
            return JsonScan::More { value_end: at, in_string, escaped };
        }
        at += c.len_utf8();
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
            escaped = false;
        }
    }
    JsonScan::More { value_end: buffer.len(), in_string, escaped }
}

/// What text held as calls of the JSON form without their marker is.
enum Judged {
    /// Not decided yet.
    Wait,
    /// The calls it holds.
    Calls(Vec<(String, Json)>),
    /// Text.
    Text,
    /// Calls, and a request that allows one: text, and no more calls to read.
    Several,
}

/// Whether a text starts with a piece, white space in the piece standing for
/// any white space in the text.
enum Loose {
    /// It does, with this many bytes.
    Is(usize),
    /// It does not.
    Not,
    /// It is too short to tell.
    More,
}

/// Compares `text` with the start of `piece`, a run of white space in `piece`
/// matching a run of any length (also none) in `text`: the model writes
/// ` }\n</tool_call>` as often as `}\n</tool_call>`.
fn loose_prefix(text: &str, piece: &str) -> Loose {
    // White space before the piece is no part of it.
    let mut at = text.len() - text.trim_start_matches(is_space).len();
    let mut want = piece.chars().peekable();
    while let Some(c) = want.next() {
        if is_space(c) {
            while want.next_if(|c| is_space(*c)).is_some() {}
            at += text[at..].len() - text[at..].trim_start_matches(is_space).len();
            continue;
        }
        match text[at..].chars().next() {
            None => return Loose::More,
            Some(t) if t == c => at += t.len_utf8(),
            Some(_) => return Loose::Not,
        }
    }
    Loose::Is(at)
}
