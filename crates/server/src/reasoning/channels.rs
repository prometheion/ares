//! Sorting a reply written in named channels (`<|start|>assistant
//! to=self<|message|>...<|eom|>`, then the answer or a tool call in another
//! channel). The reasoning recipient goes to `reasoning`, every other recipient
//! to `content`; the channel framing itself is layout and is never returned.

use ares_api::ChannelFormat;

use super::Split;
use crate::sorter::{is_space, partial_suffix};

/// The most a recipient name may take before a header is taken as text.
const MAX_RECIPIENT: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Header,
    Reasoning,
    Content,
    Done,
}

#[derive(Debug, Clone)]
pub(crate) struct ChannelSplitter {
    format: ChannelFormat,
    buffer: String,
    state: State,
    first: bool,
    finished: bool,
    /// Whether a body of the reasoning or content kind has been emitted already, and
    /// whether the channel being read has not emitted any body yet.
    reasoning_written: bool,
    content_written: bool,
    body_start: bool,
    /// The marker that opens a call of a tool: one that ends a body right before its
    /// channel's end opens no call and is layout (see [`ChannelSplitter::dropping`]).
    marker: Option<String>,
}

impl ChannelSplitter {
    pub fn extracting(format: &ChannelFormat) -> Self {
        Self {
            format: format.clone(),
            buffer: String::new(),
            state: State::Header,
            first: true,
            finished: false,
            reasoning_written: false,
            content_written: false,
            body_start: true,
            marker: None,
        }
    }

    pub fn continuing_reasoning(format: &ChannelFormat) -> Self {
        Self {
            format: format.clone(),
            buffer: String::new(),
            state: State::Reasoning,
            first: false,
            finished: false,
            reasoning_written: false,
            content_written: false,
            body_start: false,
            marker: None,
        }
    }

    pub fn continuing_content(format: &ChannelFormat) -> Self {
        Self {
            format: format.clone(),
            buffer: String::new(),
            state: State::Content,
            first: false,
            finished: false,
            reasoning_written: false,
            content_written: false,
            body_start: false,
            marker: None,
        }
    }

    /// The same splitter for a reply that may call tools, whose calls open with `marker`. A
    /// model may end a message with a bare marker (while planning a call in a commentary
    /// channel, before the call in the tool's own channel): that marker, and the white space
    /// before it, is dropped from a body of content. A marker anywhere else in it is text,
    /// such as an answer that explains the format, and in the reasoning channel (where it
    /// names no call) it is reasoning.
    pub fn dropping(mut self, marker: &str) -> Self {
        self.marker = (!marker.is_empty()).then(|| marker.to_owned());
        self
    }

    pub fn push(&mut self, text: &str) -> Split {
        self.buffer.push_str(text);
        self.sort()
    }

    pub fn finish(&mut self) -> Split {
        self.finished = true;
        self.sort()
    }

    fn sort(&mut self) -> Split {
        let mut split = Split::default();
        loop {
            let progressed = match self.state {
                State::Header => self.header(),
                State::Reasoning => self.body(&mut split, true),
                State::Content => self.body(&mut split, false),
                State::Done => {
                    self.buffer.clear();
                    false
                }
            };
            if !progressed {
                return split;
            }
        }
    }

    fn header(&mut self) -> bool {
        // After a channel has ended, allow layout whitespace before a turn
        // start, but never strip the space that is part of `recipient`.
        if !self.first && !self.buffer.is_empty() {
            let trimmed = self.buffer.trim_start_matches(is_space);
            let skip = self.buffer.len() - trimmed.len();
            if skip > 0 {
                if trimmed.is_empty() {
                    if self.finished {
                        self.buffer.clear();
                        self.state = State::Done;
                    }
                    return false;
                }
                if trimmed.starts_with(&self.format.prompt)
                    || self.format.prompt.starts_with(trimmed)
                {
                    self.buffer.drain(..skip);
                }
            }
        }
        if self.buffer.is_empty() {
            if self.finished {
                self.state = State::Done;
            }
            return false;
        }
        let prompt = &self.format.prompt;
        if self.buffer.starts_with(prompt.as_str()) {
            self.buffer.drain(..prompt.len());
        } else if prompt.starts_with(self.buffer.as_str()) {
            if self.finished {
                self.buffer.clear();
                self.state = State::Done;
            }
            return false;
        }
        if self.buffer.is_empty() {
            if self.finished {
                self.state = State::Done;
            }
            return false;
        }
        let message = &self.format.message;
        if self.buffer.starts_with(message.as_str()) {
            self.buffer.drain(..message.len());
            self.state = State::Content;
            self.first = false;
            self.body_start = true;
            return true;
        }
        if message.starts_with(self.buffer.as_str()) {
            if self.finished {
                self.buffer.clear();
                self.state = State::Done;
            }
            return false;
        }
        let recipient_prefix = &self.format.recipient;
        if !self.buffer.starts_with(recipient_prefix.as_str()) {
            if recipient_prefix.starts_with(self.buffer.as_str()) {
                if self.finished {
                    self.buffer.clear();
                    self.state = State::Done;
                }
                return false;
            }
            // Not a channel header: keep the text rather than lose it.
            self.state = State::Content;
            return true;
        }
        let rest = &self.buffer[recipient_prefix.len()..];
        if let Some(at) = rest.find(message.as_str()) {
            let recipient = rest[..at].to_owned();
            self.buffer.drain(..recipient_prefix.len() + at + message.len());
            self.state =
                if recipient == self.format.reasoning { State::Reasoning } else { State::Content };
            self.first = false;
            self.body_start = true;
            return true;
        }
        if rest.len() > MAX_RECIPIENT {
            // A recipient that never gets its message marker is text, not a header.
            self.state = State::Content;
            return true;
        }
        if self.finished {
            // A header cut short by the token limit is dropped, not content.
            self.buffer.clear();
            self.state = State::Done;
        }
        false
    }

    fn body(&mut self, split: &mut Split, reasoning: bool) -> bool {
        let ends = [&self.format.channel_end, &self.format.turn_end];
        let found = ends
            .iter()
            .enumerate()
            .filter_map(|(which, marker)| self.buffer.find(marker.as_str()).map(|at| (which, at)))
            .min_by_key(|(_, at)| *at);
        if let Some((which, at)) = found {
            let mut ready = &self.buffer[..at];
            if !reasoning
                && let Some(marker) = &self.marker
                && let Some(before) = ready.trim_end_matches(is_space).strip_suffix(marker.as_str())
            {
                ready = before.trim_end_matches(is_space);
            }
            let ready = ready.to_owned();
            self.emit(split, reasoning, &ready);
            let marker_len = self.format_marker_len(which);
            self.buffer.drain(..at + marker_len);
            if which == 0 {
                self.state = State::Header;
                self.first = false;
            } else {
                self.state = State::Done;
            }
            return true;
        }
        if self.finished {
            let rest = std::mem::take(&mut self.buffer);
            self.emit(split, reasoning, &rest);
            self.state = State::Done;
            return false;
        }
        let ends = partial_suffix(&self.buffer, &self.format.channel_end)
            .max(partial_suffix(&self.buffer, &self.format.turn_end));
        let held = if reasoning { ends } else { ends + self.held_marker(self.buffer.len() - ends) };
        let ready = self.buffer.len() - held;
        let piece: String = self.buffer.drain(..ready).collect();
        self.emit(split, reasoning, &piece);
        false
    }

    /// How much of the first `upto` bytes of the buffer, from their end, is a call marker or the
    /// start of one, with the white space before it and after it: what may still be dropped, if
    /// the channel ends next (the rest of the buffer, from `upto`, is the start of the end).
    fn held_marker(&self, upto: usize) -> usize {
        let Some(marker) = &self.marker else { return 0 };
        let body = &self.buffer[..upto];
        let text = body.trim_end_matches(is_space);
        let start = if text.ends_with(marker.as_str()) {
            text.len() - marker.len()
        } else {
            match partial_suffix(body, marker) {
                0 => return 0,
                partial => body.len() - partial,
            }
        };
        body.len() - body[..start].trim_end_matches(is_space).len()
    }

    fn format_marker_len(&self, which: usize) -> usize {
        if which == 0 { self.format.channel_end.len() } else { self.format.turn_end.len() }
    }

    fn emit(&mut self, split: &mut Split, reasoning: bool, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.body_start {
            let written = if reasoning { self.reasoning_written } else { self.content_written };
            if written {
                if reasoning {
                    split.reasoning.push_str("\n\n");
                } else {
                    split.content.push_str("\n\n");
                }
            }
            self.body_start = false;
        }
        if reasoning {
            split.reasoning.push_str(text);
            self.reasoning_written = true;
        } else {
            split.content.push_str(text);
            self.content_written = true;
        }
    }
}
