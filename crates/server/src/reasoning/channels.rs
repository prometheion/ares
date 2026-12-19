//! Sorting a reply written in named channels (`<|start|>assistant
//! to=self<|message|>...<|eom|>`, then the answer or a tool call in another
//! channel). The reasoning recipient goes to `reasoning`, every other recipient
//! to `content`; the channel framing itself is layout and is never returned.

use ares_api::ChannelFormat;

use super::Split;
use crate::sorter::{is_space, partial_suffix};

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
}

impl ChannelSplitter {
    pub fn extracting(format: &ChannelFormat) -> Self {
        Self {
            format: format.clone(),
            buffer: String::new(),
            state: State::Header,
            first: true,
            finished: false,
        }
    }

    pub fn continuing_reasoning(format: &ChannelFormat) -> Self {
        Self {
            format: format.clone(),
            buffer: String::new(),
            state: State::Reasoning,
            first: false,
            finished: false,
        }
    }

    pub fn continuing_content(format: &ChannelFormat) -> Self {
        Self {
            format: format.clone(),
            buffer: String::new(),
            state: State::Content,
            first: false,
            finished: false,
        }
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
                State::Header => self.header(&mut split),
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

    fn header(&mut self, split: &mut Split) -> bool {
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
        } else if !self.finished
            && !self.buffer.starts_with(&self.format.recipient)
            && prompt.starts_with(self.buffer.as_str())
        {
            return false;
        }
        if self.buffer.is_empty() {
            if self.finished {
                self.state = State::Done;
            }
            return false;
        }
        let recipient_prefix = &self.format.recipient;
        if !self.buffer.starts_with(recipient_prefix.as_str()) {
            if !self.finished && recipient_prefix.starts_with(self.buffer.as_str()) {
                return false;
            }
            // Not a channel header: keep the text rather than lose it.
            self.state = State::Content;
            return true;
        }
        let message = &self.format.message;
        let rest = &self.buffer[recipient_prefix.len()..];
        if let Some(at) = rest.find(message.as_str()) {
            let recipient = rest[..at].to_owned();
            self.buffer.drain(..recipient_prefix.len() + at + message.len());
            self.state = if recipient == self.format.reasoning {
                State::Reasoning
            } else {
                State::Content
            };
            self.first = false;
            return true;
        }
        if self.finished {
            let rest = std::mem::take(&mut self.buffer);
            split.content.push_str(&rest);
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
            let ready = self.buffer[..at].to_owned();
            Self::emit(split, reasoning, &ready);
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
            Self::emit(split, reasoning, &rest);
            self.state = State::Done;
            return false;
        }
        let held = partial_suffix(&self.buffer, &self.format.channel_end)
            .max(partial_suffix(&self.buffer, &self.format.turn_end));
        let ready = self.buffer.len() - held;
        let piece: String = self.buffer.drain(..ready).collect();
        Self::emit(split, reasoning, &piece);
        false
    }

    fn format_marker_len(&self, which: usize) -> usize {
        if which == 0 {
            self.format.channel_end.len()
        } else {
            self.format.turn_end.len()
        }
    }

    fn emit(split: &mut Split, reasoning: bool, text: &str) {
        if text.is_empty() {
            return;
        }
        if reasoning {
            split.reasoning.push_str(text);
        } else {
            split.content.push_str(text);
        }
    }
}
