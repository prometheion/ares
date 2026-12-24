//! Chat templates whose assistant replies are named channels between control
//! tokens: `<|start|>assistant to=self<|message|>reasoning<|eom|>` and
//! `<|start|>assistant to=user<|message|>answer<|eot|>`. [Muse Glimmer's ATEM
//! template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) writes
//! them, and [`detect`] reads their pieces off the template by rendering
//! probe messages, as [`crate::reasoning::detect`] reads tags.

use ares_api::ChannelFormat;

use crate::chat::{ChatOptions, ChatTemplate, Message};

const REASONING: &str = "REASONING_PROBE_7f3a";
const ANSWER: &str = "ANSWER_PROBE_c91d";

fn is_space(c: char) -> bool {
    c.is_ascii_whitespace()
}

fn marker_before(text: &str) -> Option<usize> {
    let (open, close) = match text.chars().last()? {
        '>' => ('<', '>'),
        ']' => ('[', ']'),
        _ => return None,
    };
    let at = text.rfind(open)?;
    let marker = &text[at..];
    (marker.len() <= 64
        && marker.len() > 2
        && marker.ends_with(close)
        && !marker.contains(is_space))
    .then_some(marker.len())
}

fn marker_after(text: &str) -> Option<usize> {
    let close = match text.chars().next()? {
        '<' => '>',
        '[' => ']',
        _ => return None,
    };
    let len = text.find(close)? + 1;
    let marker = &text[..len];
    (marker.len() <= 64
        && marker.len() > 2
        && marker.ends_with(close)
        && !marker.contains(is_space))
    .then_some(len)
}

/// The template's channel framing, when its assistant messages use named
/// channels after the generation prompt.
pub(crate) fn detect(template: &ChatTemplate) -> Option<ChannelFormat> {
    let user = Message::new("user", "Hi");
    let no_gen = ChatOptions { add_generation_prompt: false, ..ChatOptions::default() };
    let with_gen = ChatOptions { add_generation_prompt: true, ..no_gen.clone() };
    let full = template.render(std::slice::from_ref(&user), &[], &with_gen).ok()?;
    let base = template.render(std::slice::from_ref(&user), &[], &no_gen).ok()?;
    let mut common = full.bytes().zip(base.bytes()).take_while(|(a, b)| a == b).count();
    while !full.is_char_boundary(common) {
        common -= 1;
    }
    let prompt = full[common..].to_owned();
    if prompt.is_empty() {
        return None;
    }

    let mut assistant = Message::new("assistant", ANSWER);
    assistant.reasoning_content = REASONING.to_owned();
    let text = template.render(&[user.clone(), assistant], &[], &no_gen).ok()?;
    let rpos = text.find(REASONING)?;
    let before = &text[..rpos];
    let ppos = before.rfind(&prompt)?;
    let reason_suffix = before[ppos + prompt.len()..].trim_end_matches(is_space);
    let message_len = marker_before(reason_suffix)?;
    let message = &reason_suffix[reason_suffix.len() - message_len..];
    let reason_head = &reason_suffix[..reason_suffix.len() - message_len];

    let content_text =
        template.render(&[user.clone(), Message::new("assistant", ANSWER)], &[], &no_gen).ok()?;
    let apos = content_text.find(ANSWER)?;
    let before_answer = &content_text[..apos];
    let ppos = before_answer.rfind(&prompt)?;
    let content_suffix = before_answer[ppos + prompt.len()..].trim_end_matches(is_space);
    let content_message_len = marker_before(content_suffix)?;
    if &content_suffix[content_suffix.len() - content_message_len..] != message {
        return None;
    }
    let content_head = &content_suffix[..content_suffix.len() - content_message_len];

    let mut common_head = reason_head
        .chars()
        .zip(content_head.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len_utf8())
        .sum::<usize>();
    // The recipient name is a word: `self` and `summary` share ` to=s`, whose
    // `s` belongs to neither prefix. Cut back to the last non-alphanumeric
    // character (for example the `=` of ` to=`).
    while common_head > 0 {
        let last = reason_head[..common_head].chars().next_back().unwrap();
        if !last.is_alphanumeric() {
            break;
        }
        common_head -= last.len_utf8();
    }
    if common_head == 0 {
        return None;
    }
    let recipient = &reason_head[..common_head];
    let reasoning = &reason_head[common_head..];
    let content = &content_head[common_head..];
    if reasoning.is_empty() || content.is_empty() || reasoning == content {
        return None;
    }

    let after_reasoning = &text[rpos + REASONING.len()..];
    let after_reasoning = after_reasoning.trim_start_matches(is_space);
    let channel_end_len = marker_after(after_reasoning)?;
    let channel_end = &after_reasoning[..channel_end_len];

    // Between the reasoning and the answer stands the closing tag and then the
    // content channel's opening.
    let rest = &after_reasoning[channel_end_len..];
    let answer_at = rest.find(ANSWER)?;
    let between = rest[..answer_at].trim_matches(is_space);
    let expected = format!("{prompt}{recipient}{content}{message}");
    if between != expected {
        return None;
    }

    let after_answer = &content_text[apos + ANSWER.len()..];
    let after_answer = after_answer.trim_start_matches(is_space);
    let turn_end_len = marker_after(after_answer)?;
    let turn_end = &after_answer[..turn_end_len];
    if !after_answer[turn_end_len..].trim_matches(is_space).is_empty() {
        return None;
    }
    if channel_end == turn_end {
        return None;
    }

    Some(ChannelFormat {
        prompt,
        recipient: recipient.to_owned(),
        message: message.to_owned(),
        channel_end: channel_end.to_owned(),
        turn_end: turn_end.to_owned(),
        reasoning: reasoning.to_owned(),
    })
}

/// The `(recipient, body)` channels of `text` as `format` frames them.
pub(crate) fn channels_of(text: &str, format: &ChannelFormat) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(rel) = text[at..].find(&format.prompt) {
        let start = at + rel + format.prompt.len();
        let Some(rest) = text[start..].strip_prefix(&format.recipient) else {
            at = start;
            continue;
        };
        let Some(message_at) = rest.find(&format.message) else { break };
        let recipient = rest[..message_at].to_owned();
        let body_start = start + format.recipient.len() + message_at + format.message.len();
        let body_rest = &text[body_start..];
        let found = [&format.channel_end, &format.turn_end]
            .into_iter()
            .filter_map(|marker| body_rest.find(marker.as_str()).map(|at| (marker, at)))
            .min_by_key(|(_, at)| *at);
        match found {
            Some((marker, end)) => {
                out.push((recipient, body_rest[..end].to_owned()));
                at = body_start + end + marker.len();
            }
            None => {
                out.push((recipient, body_rest.to_owned()));
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: &str = concat!(
        "{%- for m in messages -%}",
        "{%- if m.role == 'user' -%}<|start|>user<|message|>{{ m.content }}<|eot|>",
        "{%- elif m.role == 'assistant' -%}",
        "{%- if m.reasoning_content -%}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{%- endif -%}",
        "{%- if m.content -%}<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>{%- endif -%}",
        "{%- endif -%}{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}",
    );

    #[test]
    fn the_channel_framing_is_read_off_the_template() {
        let template = ChatTemplate::new(TEMPLATE, "", "").unwrap();
        let format = detect(&template).unwrap();
        assert_eq!(format.prompt, "<|start|>assistant");
        assert_eq!(format.recipient, " to=");
        assert_eq!(format.message, "<|message|>");
        assert_eq!(format.channel_end, "<|eom|>");
        assert_eq!(format.turn_end, "<|eot|>");
        assert_eq!(format.reasoning, "self");
        let channels = channels_of(
            "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>answer<|eot|>",
            &format,
        );
        assert_eq!(
            channels,
            [("self".to_owned(), "think".to_owned()), ("user".to_owned(), "answer".to_owned())]
        );
    }

    /// A turn's end that is shorter than a channel's end is skipped by its own length.
    #[test]
    fn a_turn_end_is_skipped_by_its_own_length() {
        let template =
            ChatTemplate::new(&TEMPLATE.replace("<|eom|>", "<|end_of_message|>"), "", "").unwrap();
        let format = detect(&template).unwrap();
        assert_eq!(format.channel_end, "<|end_of_message|>");
        let one = "<|start|>assistant to=user<|message|>a<|eot|>";
        let two = format!("{one}<|start|>assistant to=user<|message|>b<|end_of_message|>");
        let bodies = |text: &str| {
            channels_of(text, &format).into_iter().map(|(_, body)| body).collect::<Vec<_>>()
        };
        assert_eq!(bodies(one), ["a"]);
        assert_eq!(bodies(&two), ["a", "b"]);
    }
}
