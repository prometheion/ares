//! How a chat template writes the calls of tools.
//!
//! A model calls a tool by writing the call into its reply, in the form its
//! chat template writes the calls of earlier turns into the prompt.
//! [`ChatTemplate::tool_format`] reads that form off the template into a
//! [`ToolFormat`]: it renders an
//! assistant message that calls made-up tools with made-up arguments, finds the
//! names, keys and values in the text, and takes what stands between them as
//! the pieces of the format. Nothing is known by the name of a model.
//!
//! Two forms are understood. The first is the one of Qwen3.8's template: the
//! name of the tool in a tag, and every argument between a tag that names it
//! and a tag that closes it, a string as it is and every other value as JSON.
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! The second is Hermes' and Qwen2.5's: a call is one JSON object between tags,
//! the name first and then the arguments as an object.
//!
//! ```text
//! <tool_call>
//! {"name": "NAME", "arguments": {"KEY": VALUE}}
//! </tool_call>
//! ```
//!
//! The third is DeepSeek-V4.1's DSML: a block of calls, each with the name in
//! a tag, and each argument named with a `string` attribute that tells whether
//! its value is text or JSON.
//!
//! ```text
//! <|DSML| calls>
//! <|DSML| invoke name="NAME">
//! <|DSML| parameter name="KEY" string="true">VALUE</|DSML| parameter>
//! <|DSML| parameter name="NUMBER" string="false">3</|DSML| parameter>
//! </|DSML| invoke>
//! </|DSML| calls>
//! ```
//!
//! The pieces are checked: the calls of the rendered message are written again
//! from the pieces, and a template whose text is not exactly that has no format
//! here. Templates that write a call another way (the arguments as a string
//! of JSON, the name after the arguments, several calls in one array) are
//! among those.

use ares_api::{ChannelFormat, DsmlFormat, Json, Tool, ToolCall, ToolFormat};

use crate::chat::{ChatOptions, ChatTemplate, Message};

const ANSWER: &str = "ANSWER_PROBE_c91d";
const FIRST: &str = "tool_probe_a41c";
const SECOND: &str = "tool_probe_b72e";
const THIRD: &str = "tool_probe_c93f";
const TEXT_KEY: &str = "key_probe_d15a";
const TEXT_VALUE: &str = "VALUE_PROBE_e26b";
const NUMBER_KEY: &str = "key_probe_f37c";
const NUMBER_VALUE: &str = "7204";
const LAST_KEY: &str = "key_probe_a48d";
const LAST_VALUE: &str = "VALUE_PROBE_b59e";

/// Reads the format off `template`, or `None` if the template writes calls in
/// another form, or not at all ([`ChatTemplate::tool_format`]).
pub(crate) fn detect(template: &ChatTemplate) -> Option<ToolFormat> {
    if let Some(channels) = crate::channels::detect(template) {
        return channel_format(template, &channels);
    }
    let text = rendered(template, true)?;
    // The names stand in the list of tools too, which comes first.
    if let Some(at) = text.find(ANSWER) {
        let calls = &text[at + ANSWER.len()..];
        return tagged(calls, false)
            .or_else(|| json_object(calls, false))
            .or_else(|| dsml(calls, false));
    }
    // A template that writes no text for an assistant turn that calls tools
    // (Hermes' does not) has no answer to start from: render again without
    // the list of tools, so that the names stand only in the calls, and read
    // from the start of the conversation. The white space before the first
    // call is the piece that precedes the calls; what comes before that is
    // the template's own turn start.
    let text = rendered(template, false)?;
    tagged(&text, true).or_else(|| json_object(&text, true)).or_else(|| dsml(&text, true))
}

/// What the text before the first call and the text between two calls have
/// in common, split into the pieces of a format. `bare`: the text before the
/// first call is the conversation up to it, not only what follows an answer;
/// `skip` is then how much of the text is the template's own, to cut off
/// before the pieces are written again.
fn opening<'a>(lead: &'a str, call_to_call: &'a str, bare: bool) -> Option<Opening<'a>> {
    let shared = common_suffix(call_to_call, lead);
    let call_open = shared.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let mut before_calls = lead.strip_suffix(call_open)?;
    let mut skip = 0;
    if bare {
        let white = before_calls.len()
            - before_calls.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
        skip = before_calls.len() - white;
        before_calls = &before_calls[skip..];
    }
    let closed = call_to_call.strip_suffix(call_open)?;
    let call_close = closed.trim_end_matches(|c: char| c.is_ascii_whitespace());
    let between_calls = &closed[call_close.len()..];
    Some(Opening { call_open, before_calls, call_close, between_calls, skip })
}

struct Opening<'a> {
    call_open: &'a str,
    before_calls: &'a str,
    call_close: &'a str,
    between_calls: &'a str,
    skip: usize,
}

/// The tagged form in `calls`, the text of the rendered message after its
/// answer.
fn tagged(calls: &str, bare: bool) -> Option<ToolFormat> {
    let mut rest = calls;
    let mut gaps = Vec::new();
    for probe in
        [FIRST, TEXT_KEY, TEXT_VALUE, NUMBER_KEY, NUMBER_VALUE, SECOND, LAST_KEY, LAST_VALUE, THIRD]
    {
        let at = rest.find(probe)?;
        gaps.push(&rest[..at]);
        rest = &rest[at + probe.len()..];
    }
    let [lead, name_to_key, key_close, value_to_key, _, value_to_call, _, _, _] = gaps[..] else {
        return None;
    };

    // A piece that opens something starts at its tag.
    let param_open = &name_to_key[name_to_key.rfind('<')?..];
    let name_close = name_to_key.strip_suffix(param_open)?;
    let param_close = value_to_key.strip_suffix(param_open)?;
    // From the end of one call to the name of the next, and from the text
    // of the message to the name of the first: what both end with opens a
    // call, less the white space that separates.
    let call_to_call = value_to_call.strip_prefix(param_close)?;
    let Opening { call_open, before_calls, call_close, between_calls, skip } =
        opening(lead, call_to_call, bare)?;

    let format = ToolFormat {
        call_open: call_open.to_owned(),
        name_close: name_close.to_owned(),
        param_open: param_open.to_owned(),
        key_close: key_close.to_owned(),
        param_close: param_close.to_owned(),
        call_close: call_close.to_owned(),
        before_calls: before_calls.to_owned(),
        between_calls: between_calls.to_owned(),
        dsml: None,
    };
    let pieces = [
        &format.call_open,
        &format.name_close,
        &format.param_open,
        &format.key_close,
        &format.param_close,
        &format.call_close,
    ];
    if pieces.iter().any(|piece| piece.is_empty()) || format.trigger().is_empty() {
        return None;
    }
    // The pieces must write the three calls exactly as the template did.
    calls[skip..].starts_with(&written(&format)).then_some(format)
}

/// What the three probe calls have as arguments.
fn probe_arguments() -> [serde_json::Value; 3] {
    use serde_json::json;
    [json!({ TEXT_KEY: TEXT_VALUE, NUMBER_KEY: 7204 }), json!({ LAST_KEY: LAST_VALUE }), json!({})]
}

/// The form with the arguments as one JSON object in `calls`: the object is
/// found by reading it after each name, and what stands around it is the
/// pieces, found as in the tagged form.
fn json_object(calls: &str, bare: bool) -> Option<ToolFormat> {
    let mut rest = calls;
    let (mut gaps, mut closes, mut objects) = (Vec::new(), Vec::new(), Vec::new());
    for (name, arguments) in [FIRST, SECOND, THIRD].iter().zip(probe_arguments()) {
        let at = rest.find(name)?;
        gaps.push(&rest[..at]);
        rest = &rest[at + name.len()..];
        let start = rest.find('{')?;
        closes.push(&rest[..start]);
        let mut values =
            serde_json::Deserializer::from_str(&rest[start..]).into_iter::<serde_json::Value>();
        if values.next()?.ok()? != arguments {
            return None;
        }
        let end = start + values.byte_offset();
        objects.push(&rest[start..end]);
        rest = &rest[end..];
    }
    let [lead, call_to_call, again] = gaps[..] else { return None };
    let name_close = closes[0];
    if call_to_call != again || closes.iter().any(|close| *close != name_close) {
        return None;
    }
    let Opening { call_open, before_calls, call_close, between_calls, skip } =
        opening(lead, call_to_call, bare)?;
    let format = ToolFormat {
        call_open: call_open.to_owned(),
        name_close: name_close.to_owned(),
        param_open: String::new(),
        key_close: String::new(),
        param_close: String::new(),
        call_close: call_close.to_owned(),
        before_calls: before_calls.to_owned(),
        between_calls: between_calls.to_owned(),
        dsml: None,
    };
    let pieces = [&format.call_open, &format.name_close, &format.call_close];
    // The marker that tells a call has begun is a tag: a call that starts with
    // the bracket of its object has none, and any JSON in a reply would be one.
    if pieces.iter().any(|piece| piece.is_empty()) || format.trigger().contains(['{', '"']) {
        return None;
    }
    // The pieces and the objects the template wrote must write the three
    // calls exactly as the template did.
    let mut text = format.before_calls.clone();
    for (index, (name, object)) in [FIRST, SECOND, THIRD].iter().zip(&objects).enumerate() {
        if index > 0 {
            text.push_str(&format.between_calls);
        }
        text.extend([&format.call_open, *name, &format.name_close, *object, &format.call_close]);
    }
    calls[skip..].starts_with(&text).then_some(format)
}

/// The DSML form in `calls`: a block of invokes whose arguments carry their
/// type in an attribute. The pieces are read off the gaps between the probes
/// of the three calls and checked against the rendering.
fn dsml(calls: &str, bare: bool) -> Option<ToolFormat> {
    let mut rest = calls;
    let mut gaps = Vec::new();
    for probe in
        [FIRST, TEXT_KEY, TEXT_VALUE, NUMBER_KEY, NUMBER_VALUE, SECOND, LAST_KEY, LAST_VALUE, THIRD]
    {
        let at = rest.find(probe)?;
        gaps.push(&rest[..at]);
        rest = &rest[at + probe.len()..];
    }
    let tail = rest;
    let [
        lead,
        name_to_key,
        text_key_to_value,
        value_to_next_key,
        number_key_to_value,
        value_to_second,
        second_to_key,
        second_key_to_value,
        second_value_to_third,
    ] = gaps[..]
    else {
        return None;
    };
    if name_to_key != second_to_key
        || text_key_to_value != second_key_to_value
        || value_to_second != second_value_to_third
    {
        return None;
    }

    // From the name of a call to the name of its first key: the name's close,
    // the gap after it, and the opening tag with the quote of the key.
    let param_open = &name_to_key[name_to_key.rfind('<')?..];
    let name_prefix = name_to_key.strip_suffix(param_open)?;
    let name_close_end = name_prefix.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
    let name_close = &name_prefix[..name_close_end];
    let invoke_gap = &name_prefix[name_close_end..];

    // From the end of the first value to the next key: the closing tag of the
    // argument, the gap between arguments and the next argument's opening tag.
    let after_param_close = value_to_next_key.strip_suffix(param_open)?;
    let param_close_end =
        after_param_close.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
    let param_close = &after_param_close[..param_close_end];
    let between_params = &after_param_close[param_close_end..];

    // The pieces between a key and its value: the closing quote of the key,
    // the type attribute with its value, and the opening tag with the quote
    // of the value. The two gaps differ only in the attribute's value.
    let prefix_len = common_prefix_len(text_key_to_value, number_key_to_value);
    if prefix_len >= text_key_to_value.len() || prefix_len >= number_key_to_value.len() {
        return None;
    }
    let key_close = &text_key_to_value[..prefix_len];
    let true_tail = &text_key_to_value[prefix_len..];
    let false_tail = &number_key_to_value[prefix_len..];
    let true_quote = true_tail.rfind('"')?;
    let false_quote = false_tail.rfind('"')?;
    let value_open = &true_tail[true_quote..];
    if value_open != &false_tail[false_quote..] {
        return None;
    }
    let string_value = &true_tail[..true_quote];
    let json_value = &false_tail[..false_quote];

    // From the end of the last value of one call to the name of the second:
    // the closing tag of the argument, the closing tag of the call, the gap
    // between calls, and the opening tag with the quote of the name.
    let after_param = value_to_second.strip_prefix(param_close)?;
    let invoke_open_at = after_param.rfind('<')?;
    let invoke_open = &after_param[invoke_open_at..];
    let before_invoke = &after_param[..invoke_open_at];
    let before_invoke_end = before_invoke.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
    let between_calls = &before_invoke[before_invoke_end..];
    let before_invoke = &before_invoke[..before_invoke_end];
    let invoke_close = before_invoke.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if invoke_close.is_empty() {
        return None;
    }

    // From the answer to the name of the first call: what the template writes
    // before the block, the tag that opens it, the gap after it and the
    // opening tag with the quote of the name.
    let before_calls_open = lead.strip_suffix(invoke_open)?;
    let before_calls_end =
        before_calls_open.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
    let calls_gap = &before_calls_open[before_calls_end..];
    let before_calls_tag = &before_calls_open[..before_calls_end];
    let calls_open_at = before_calls_tag.rfind('<')?;
    let calls_open = &before_calls_tag[calls_open_at..];
    let before_calls = &before_calls_tag[..calls_open_at];

    // After the third call's name: its close, the gaps of an empty call, the
    // close of the call, the gap after the block and the tag that closes it.
    let tail = tail.strip_prefix(name_close)?;
    let tail = tail.strip_prefix(invoke_gap)?;
    let tail = tail.strip_prefix(invoke_gap)?;
    let tail = tail.strip_prefix(invoke_close)?;
    let before_close_end =
        tail.len() - tail.trim_start_matches(|c: char| c.is_ascii_whitespace()).len();
    let before_calls_close = &tail[..before_close_end];
    let calls_close_rest = &tail[before_close_end..];
    let calls_close_end = calls_close_rest.find('>')? + 1;
    let calls_close = &calls_close_rest[..calls_close_end];
    if !calls_close.starts_with('<') {
        return None;
    }

    let mut before_calls = before_calls;
    let mut skip = 0;
    if bare {
        let white = before_calls.len()
            - before_calls.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
        skip = before_calls.len() - white;
        before_calls = &before_calls[skip..];
    }

    let pieces = [
        calls_open,
        invoke_open,
        name_close,
        param_open,
        key_close,
        string_value,
        json_value,
        value_open,
        param_close,
        invoke_close,
        calls_close,
    ];
    if pieces.iter().any(|piece| piece.is_empty())
        || string_value == json_value
        || !invoke_open.starts_with('<')
        || !param_open.starts_with('<')
        || !value_open.contains('>')
        || !name_close.contains('>')
    {
        return None;
    }

    let dsml = DsmlFormat {
        before_calls: before_calls.to_owned(),
        calls_open: calls_open.to_owned(),
        calls_gap: calls_gap.to_owned(),
        between_calls: between_calls.to_owned(),
        before_calls_close: before_calls_close.to_owned(),
        calls_close: calls_close.to_owned(),
        invoke_open: invoke_open.to_owned(),
        name_close: name_close.to_owned(),
        invoke_gap: invoke_gap.to_owned(),
        invoke_close: invoke_close.to_owned(),
        param_open: param_open.to_owned(),
        key_close: key_close.to_owned(),
        string_value: string_value.to_owned(),
        json_value: json_value.to_owned(),
        value_open: value_open.to_owned(),
        param_close: param_close.to_owned(),
        between_params: between_params.to_owned(),
    };
    let legacy = ToolFormat {
        call_open: format!("{}{}{}", dsml.calls_open, dsml.calls_gap, dsml.invoke_open),
        name_close: format!("{}{}", dsml.name_close, dsml.invoke_gap),
        param_open: dsml.param_open.clone(),
        key_close: format!("{}{}{}", dsml.key_close, dsml.string_value, dsml.value_open),
        param_close: format!("{}{}", dsml.param_close, dsml.between_params),
        call_close: format!("{}{}{}", dsml.invoke_close, dsml.before_calls_close, dsml.calls_close),
        before_calls: dsml.before_calls.clone(),
        between_calls: dsml.between_calls.clone(),
        dsml: Some(dsml),
    };
    calls[skip..].starts_with(&written_dsml(legacy.dsml.as_ref()?)).then_some(legacy)
}

/// One argument of a DSML probe call: its key, its value and whether the
/// value is text.
type DsmlProbeArgument<'a> = (&'a str, &'a str, bool);

/// One probe call of the DSML form: its name and its arguments.
type DsmlProbeCall<'a> = (&'a str, &'a [DsmlProbeArgument<'a>]);

/// The calls of the probe message as the pieces of the DSML form write them.
fn written_dsml(format: &DsmlFormat) -> String {
    let mut text = format.before_calls.clone();
    text.push_str(&format.calls_open);
    text.push_str(&format.calls_gap);
    let calls: [DsmlProbeCall<'_>; 3] = [
        (FIRST, &[(TEXT_KEY, TEXT_VALUE, true), (NUMBER_KEY, NUMBER_VALUE, false)]),
        (SECOND, &[(LAST_KEY, LAST_VALUE, true)]),
        (THIRD, &[]),
    ];
    for (index, (name, arguments)) in calls.iter().enumerate() {
        if index > 0 {
            text.push_str(&format.between_calls);
        }
        text.push_str(&format.invoke_open);
        text.push_str(name);
        text.push_str(&format.name_close);
        text.push_str(&format.invoke_gap);
        for (argument, (key, value, is_string)) in arguments.iter().enumerate() {
            if argument > 0 {
                text.push_str(&format.between_params);
            }
            text.push_str(&format.param_open);
            text.push_str(key);
            text.push_str(&format.key_close);
            text.push_str(if *is_string { &format.string_value } else { &format.json_value });
            text.push_str(&format.value_open);
            text.push_str(value);
            text.push_str(&format.param_close);
        }
        text.push_str(&format.invoke_gap);
        text.push_str(&format.invoke_close);
    }
    text.push_str(&format.before_calls_close);
    text.push_str(&format.calls_close);
    text
}

/// The byte length of the common prefix of `a` and `b`.
fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).map(|(c, _)| c.len_utf8()).sum()
}

/// The call body of a template whose replies are channels: each tool call
/// channel holds the body of one call, with its own channel header outside it.
fn channel_format(template: &ChatTemplate, channels: &ChannelFormat) -> Option<ToolFormat> {
    let text = rendered(template, false)?;
    let rendered_channels = crate::channels::channels_of(&text, channels);
    let body_of = |name: &str| {
        rendered_channels
            .iter()
            .find(|(recipient, _)| recipient == name)
            .map(|(_, body)| body.as_str())
    };
    let (first, second, third) = (body_of(FIRST)?, body_of(SECOND)?, body_of(THIRD)?);
    let at = first.find(FIRST)?;
    let call_open = &first[..at];
    let rest = &first[at + FIRST.len()..];
    let key_at = rest.find(TEXT_KEY)?;
    let name_to_key = &rest[..key_at];
    let param_open = &name_to_key[name_to_key.rfind('<')?..];
    let name_close = name_to_key.strip_suffix(param_open)?;
    let after_key = &rest[key_at + TEXT_KEY.len()..];
    let value_at = after_key.find(TEXT_VALUE)?;
    let key_close = &after_key[..value_at];
    let after_value = &after_key[value_at + TEXT_VALUE.len()..];
    let number_key_at = after_value.find(NUMBER_KEY)?;
    let param_close = after_value[..number_key_at].strip_suffix(param_open)?;
    let after_number_key = &after_value[number_key_at + NUMBER_KEY.len()..];
    let number_value_at = after_number_key.find(NUMBER_VALUE)?;
    if &after_number_key[..number_value_at] != key_close {
        return None;
    }
    let after_number_value = &after_number_key[number_value_at + NUMBER_VALUE.len()..];
    let call_close = after_number_value.strip_prefix(param_close)?;
    let format = ToolFormat {
        call_open: call_open.to_owned(),
        name_close: name_close.to_owned(),
        param_open: param_open.to_owned(),
        key_close: key_close.to_owned(),
        param_close: param_close.to_owned(),
        call_close: call_close.to_owned(),
        before_calls: String::new(),
        between_calls: String::new(),
        dsml: None,
    };
    let pieces = [
        &format.call_open,
        &format.name_close,
        &format.param_open,
        &format.key_close,
        &format.param_close,
        &format.call_close,
    ];
    if pieces.iter().any(|piece| piece.is_empty()) || format.trigger().is_empty() {
        return None;
    }
    let one = |name: &str, args: &[(&str, &str)]| -> String {
        let mut text = String::new();
        text.push_str(&format.call_open);
        text.push_str(name);
        text.push_str(&format.name_close);
        for (key, value) in args {
            text.push_str(&format.param_open);
            text.push_str(key);
            text.push_str(&format.key_close);
            text.push_str(value);
            text.push_str(&format.param_close);
        }
        text.push_str(&format.call_close);
        text
    };
    let first_written = one(FIRST, &[(TEXT_KEY, TEXT_VALUE), (NUMBER_KEY, NUMBER_VALUE)]);
    let second_written = one(SECOND, &[(LAST_KEY, LAST_VALUE)]);
    let third_written = one(THIRD, &[]);
    (first == first_written && second == second_written && third == third_written).then_some(format)
}

/// The calls of the probe message as the pieces of `format` write them.
fn written(format: &ToolFormat) -> String {
    let mut text = format.before_calls.clone();
    let calls: [(&str, &[(&str, &str)]); 3] = [
        (FIRST, &[(TEXT_KEY, TEXT_VALUE), (NUMBER_KEY, NUMBER_VALUE)]),
        (SECOND, &[(LAST_KEY, LAST_VALUE)]),
        (THIRD, &[]),
    ];
    for (index, (name, arguments)) in calls.iter().enumerate() {
        if index > 0 {
            text.push_str(&format.between_calls);
        }
        text.push_str(&format.call_open);
        text.push_str(name);
        text.push_str(&format.name_close);
        for (key, value) in *arguments {
            text.push_str(&format.param_open);
            text.push_str(key);
            text.push_str(&format.key_close);
            text.push_str(value);
            text.push_str(&format.param_close);
        }
        text.push_str(&format.call_close);
    }
    text
}

/// A conversation in which the assistant calls three tools, rendered.
fn rendered(template: &ChatTemplate, with_tools: bool) -> Option<String> {
    let call = |name: &str, arguments: Json| ToolCall {
        id: Some(format!("call_{name}")),
        name: name.to_owned(),
        arguments,
    };
    let text = |value: &str| Json::String(value.to_owned());
    let mut assistant = Message::new("assistant", ANSWER);
    assistant.tool_calls = vec![
        call(
            FIRST,
            Json::Object(vec![
                (TEXT_KEY.to_owned(), text(TEXT_VALUE)),
                (NUMBER_KEY.to_owned(), Json::Int(7204)),
            ]),
        ),
        call(SECOND, Json::Object(vec![(LAST_KEY.to_owned(), text(LAST_VALUE))])),
        call(THIRD, Json::Object(Vec::new())),
    ];
    let mut messages = vec![Message::new("user", "Hi"), assistant];
    for name in [FIRST, SECOND, THIRD] {
        let mut result = Message::new("tool", "done");
        result.name = name.to_owned();
        result.tool_call_id = format!("call_{name}");
        messages.push(result);
    }
    let tools: Vec<Tool> = [FIRST, SECOND, THIRD]
        .iter()
        .take(if with_tools { 3 } else { 0 })
        .map(|name| Tool {
            name: (*name).to_owned(),
            description: "A tool.".to_owned(),
            parameters: Json::Object(vec![("type".to_owned(), text("object"))]),
        })
        .collect();
    template
        .render(
            &messages,
            &tools,
            &ChatOptions { add_generation_prompt: false, ..ChatOptions::default() },
        )
        .ok()
}

/// The longest text both `a` and `b` end with.
fn common_suffix<'a>(a: &'a str, b: &str) -> &'a str {
    let same = a.bytes().rev().zip(b.bytes().rev()).take_while(|(x, y)| x == y).count();
    let mut at = a.len() - same;
    while !a.is_char_boundary(at) {
        at += 1;
    }
    &a[at..]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The part of Qwen3.8's template that writes an assistant message and the
    /// results of its calls.
    const TAGGED: &str = r#"{%- if tools %}{{- '<|im_start|>system\n<tools>' }}{%- for tool in tools %}{{- '\n' }}{{- tool | tojson }}{%- endfor %}{{- '\n</tools><|im_end|>\n' }}{%- endif %}
{%- for message in messages %}
{%- if message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' + message.content }}
{%- for tool_call in message.tool_calls %}
{%- set tool_call = tool_call.function %}
{%- if loop.first %}{{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}{%- else %}{{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}{%- endif %}
{%- for args_name, args_value in tool_call.arguments|items %}
{{- '<parameter=' + args_name + '>\n' }}
{%- set args_value = args_value | string if args_value is string else args_value | tojson %}
{{- args_value }}
{{- '\n</parameter>\n' }}
{%- endfor %}
{{- '</function>\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endif %}
{%- endfor %}"#;

    /// Hermes' form: a call is one JSON object between the tags.
    const AS_JSON: &str = r#"{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' + message.content }}
{%- for tool_call in message.tool_calls %}
{{- '\n<tool_call>\n{"name": "' + tool_call.function.name + '", "arguments": ' + (tool_call.function.arguments | tojson) + '}\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- endfor %}"#;

    fn template(source: &str) -> ChatTemplate {
        ChatTemplate::new(source, "", "").expect("the template compiles")
    }

    #[test]
    fn the_tags_of_a_call_are_read_off_the_template() {
        let format = detect(&template(TAGGED)).expect("a format");
        assert_eq!(
            format,
            ToolFormat {
                call_open: "<tool_call>\n<function=".into(),
                name_close: ">\n".into(),
                param_open: "<parameter=".into(),
                key_close: ">\n".into(),
                param_close: "\n</parameter>\n".into(),
                call_close: "</function>\n</tool_call>".into(),
                before_calls: "\n\n".into(),
                between_calls: "\n".into(),
                dsml: None,
            },
        );
        assert_eq!(format.trigger(), "<tool_call>");
    }

    #[test]
    fn a_template_that_writes_calls_in_no_known_form_has_no_format() {
        // The arguments as a string of JSON, the name after the arguments, a
        // call that has no tags to tell it by.
        let as_string = AS_JSON.replace(
            "(tool_call.function.arguments | tojson)",
            "(tool_call.function.arguments | tojson | tojson)",
        );
        assert_eq!(detect(&template(&as_string)), None);
        let arguments_first = r#"{%- for message in messages %}
{{- message.content }}
{%- for tool_call in message.tool_calls %}
{{- '\n<tool_call>\n{"arguments": ' + (tool_call.function.arguments | tojson) + ', "name": "' + tool_call.function.name + '"}\n</tool_call>' }}
{%- endfor %}
{%- endfor %}"#;
        assert_eq!(detect(&template(arguments_first)), None);
        let no_tags = AS_JSON.replace("<tool_call>", "").replace("</tool_call>", "");
        assert_eq!(detect(&template(&no_tags)), None);
        let plain = "{%- for m in messages %}{{- m.role + ': ' + m.content + '\n' }}{%- endfor %}";
        assert_eq!(detect(&template(plain)), None);
    }

    #[test]
    fn a_call_as_a_json_object_between_tags_is_a_format() {
        let format = detect(&template(AS_JSON)).expect("a format");
        assert_eq!(
            format,
            ToolFormat {
                call_open: "<tool_call>\n{\"name\": \"".into(),
                name_close: "\", \"arguments\": ".into(),
                param_open: String::new(),
                key_close: String::new(),
                param_close: String::new(),
                call_close: "}\n</tool_call>".into(),
                before_calls: "\n".into(),
                between_calls: "\n".into(),
                dsml: None,
            },
        );
        assert!(format.json_arguments());
        assert_eq!(format.trigger(), "<tool_call>");
        assert_eq!(format.after_trigger(), "\n{\"name\": \"");
        // The tagged form is not.
        assert!(!detect(&template(TAGGED)).expect("a format").json_arguments());
    }

    /// The DSML form of DeepSeek-V4.1: a block of calls with typed arguments.
    const DSML_TEMPLATE: &str = "{%- for m in messages -%}\
        {%- if m.role == 'assistant' -%}{{- m.content -}}\
        {%- for tc in m.tool_calls -%}\
        {%- set fn = tc.function -%}\
        {%- if loop.first -%}{{- '\\n\\n<\u{ff5c}DSML\u{ff5c} calls>\\n' -}}{%- endif -%}\
        {%- if not loop.first -%}{{- '\\n' -}}{%- endif -%}\
        {{- '<\u{ff5c}DSML\u{ff5c} invoke name=\"' + fn.name + '\">\\n' -}}\
        {%- for k, v in fn.arguments|items -%}\
        {%- if not loop.first -%}{{- '\\n' -}}{%- endif -%}\
        {{- '<\u{ff5c}DSML\u{ff5c} parameter name=\"' + k + '\" string=\"' + ('true' if v is string else 'false') + '\">' + (v if v is string else v|tojson) + '</\u{ff5c}DSML\u{ff5c} parameter>' -}}\
        {%- endfor -%}\
        {{- '\\n</\u{ff5c}DSML\u{ff5c} invoke>' -}}\
        {%- endfor -%}\
        {{- '\\n</\u{ff5c}DSML\u{ff5c} calls>' -}}\
        {%- endif -%}\
        {%- endfor -%}";

    #[test]
    fn the_dsml_tags_of_a_call_are_read_off_the_template() {
        let format = detect(&template(DSML_TEMPLATE)).expect("a DSML format");
        assert_eq!(format.trigger(), "<\u{ff5c}DSML\u{ff5c} calls>");
        assert_eq!(format.after_trigger(), "\n<\u{ff5c}DSML\u{ff5c} invoke name=\"");
        let dsml = format.dsml.clone().expect("the DSML pieces");
        assert_eq!(dsml.before_calls, "\n\n");
        assert_eq!(dsml.calls_open, "<\u{ff5c}DSML\u{ff5c} calls>");
        assert_eq!(dsml.calls_gap, "\n");
        assert_eq!(dsml.between_calls, "\n");
        assert_eq!(dsml.before_calls_close, "\n");
        assert_eq!(dsml.calls_close, "</\u{ff5c}DSML\u{ff5c} calls>");
        assert_eq!(dsml.invoke_open, "<\u{ff5c}DSML\u{ff5c} invoke name=\"");
        assert_eq!(dsml.name_close, "\">");
        assert_eq!(dsml.invoke_gap, "\n");
        assert_eq!(dsml.invoke_close, "</\u{ff5c}DSML\u{ff5c} invoke>");
        assert_eq!(dsml.param_open, "<\u{ff5c}DSML\u{ff5c} parameter name=\"");
        assert_eq!(dsml.key_close, "\" string=\"");
        assert_eq!((dsml.string_value.as_str(), dsml.json_value.as_str()), ("true", "false"));
        assert_eq!(dsml.value_open, "\">");
        assert_eq!(dsml.param_close, "</\u{ff5c}DSML\u{ff5c} parameter>");
        assert_eq!(dsml.between_params, "\n");
        assert!(!format.json_arguments());

        // Another template spelling the block and the tags differently is read
        // the same way.
        let other = DSML_TEMPLATE.replace(" calls>", "function_calls>");
        let format = detect(&template(&other)).expect("the other DSML format");
        let dsml = format.dsml.expect("the DSML pieces");
        assert_eq!(dsml.calls_open, "<\u{ff5c}DSML\u{ff5c}function_calls>");
        assert_eq!(dsml.calls_close, "</\u{ff5c}DSML\u{ff5c}function_calls>");

        // A template without the type attribute, or with the block missing, is
        // no form this knows.
        let untyped = DSML_TEMPLATE
            .replace("'\" string=\"' + ('true' if v is string else 'false') + '\">'", "'\">'");
        assert_eq!(detect(&template(&untyped)), None);
        let no_block = DSML_TEMPLATE
            .replace("{{- '\\n\\n<\u{ff5c}DSML\u{ff5c} calls>\\n' -}}", "")
            .replace("{{- '\\n</\u{ff5c}DSML\u{ff5c} calls>' -}}", "");
        assert_eq!(detect(&template(&no_block)), None);
    }

    /// A template that frames replies in named channels and writes each tool
    /// call as an ATEM body in the channel named after the tool (Muse
    /// Glimmer's form).
    const CHANNELS: &str = r#"{%- macro render_atem(tc) -%}
{{- '<atem:function_calls>\n<atem:invoke name="' -}}{{- tc.function.name -}}{{- '">\n' -}}
{%- for key, value in tc.function.arguments|items -%}
{{- '<atem:parameter name="' -}}{{- key -}}{{- '">' -}}{{- value -}}{{- '</atem:parameter>\n' -}}
{%- endfor -%}
{{- '</atem:invoke>\n</atem:function_calls>' -}}
{%- endmacro -%}
{%- for message in messages -%}
{%- if message.role == 'user' -%}<|start|>user<|message|>{{ message.content }}<|eot|>
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content -%}<|start|>assistant to=self<|message|>{{ message.reasoning_content }}<|eom|>{%- endif -%}
{%- if message.tool_calls -%}
{%- if message.content -%}<|start|>assistant to=commentary<|message|>{{ message.content }}<|eom|>{%- endif -%}
{%- for tool_call in message.tool_calls -%}
<|start|>assistant to={{ tool_call.function.name }}<|message|>{{ render_atem(tool_call) }}{{ '<|eot|>' if loop.last else '<|eom|>' }}
{%- endfor -%}
{%- elif message.content -%}<|start|>assistant to=user<|message|>{{ message.content }}<|eot|>{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}"#;

    #[test]
    fn the_calls_of_a_channel_template_are_read_off_its_tool_channels() {
        let template = template(CHANNELS);
        let format = detect(&template).expect("a channel format");
        assert_eq!(
            format,
            ToolFormat {
                call_open: "<atem:function_calls>\n<atem:invoke name=\"".into(),
                name_close: "\">\n".into(),
                param_open: "<atem:parameter name=\"".into(),
                key_close: "\">".into(),
                param_close: "</atem:parameter>\n".into(),
                call_close: "</atem:invoke>\n</atem:function_calls>".into(),
                before_calls: String::new(),
                between_calls: String::new(),
                dsml: None,
            },
        );
        assert_eq!(format.trigger(), "<atem:function_calls>");
        let thinking = template.thinking_format().expect("channel thinking");
        let channels = thinking.channels.expect("the channel framing");
        assert_eq!(
            (channels.prompt.as_str(), channels.reasoning.as_str()),
            ("<|start|>assistant", "self")
        );
        assert_eq!(
            (thinking.prompt_on.as_str(), thinking.end.as_str()),
            ("<|start|>assistant", "<|eom|>")
        );
        // The rendered assistant turn has the commentary channel and one
        // channel per call, each call body framed by the format's pieces.
        let text = rendered(&template, false).expect("a rendering");
        let own = crate::channels::channels_of(&text, &channels);
        assert_eq!(own.len(), 4);
        assert_eq!(own[0], ("commentary".to_owned(), ANSWER.to_owned()));
        let body = |name: &str, args: &[(&str, &str)]| {
            let mut body = format!("{}{name}{}", format.call_open, format.name_close);
            for (key, value) in args {
                body.push_str(&format!(
                    "{}{key}{}{value}{}",
                    format.param_open, format.key_close, format.param_close
                ));
            }
            body.push_str(&format.call_close);
            body
        };
        assert_eq!(
            own[1],
            (FIRST.to_owned(), body(FIRST, &[(TEXT_KEY, TEXT_VALUE), (NUMBER_KEY, NUMBER_VALUE)]))
        );
        assert_eq!(own[2], (SECOND.to_owned(), body(SECOND, &[(LAST_KEY, LAST_VALUE)])));
        assert_eq!(own[3], (THIRD.to_owned(), body(THIRD, &[])));
    }

    #[test]
    fn other_tags_in_the_same_form_are_a_format_too() {
        let other = TAGGED
            .replace("tool_call>", "call>")
            .replace("<function=", "<fn=")
            .replace("</function>", "</fn>")
            .replace("parameter", "arg");
        let format = detect(&template(&other)).expect("a format");
        assert_eq!(format.call_open, "<call>\n<fn=");
        assert_eq!(format.param_close, "\n</arg>\n");
        assert_eq!(format.call_close, "</fn>\n</call>");
        assert_eq!(format.trigger(), "<call>");
    }

    #[test]
    fn a_channel_end_longer_than_the_turn_end_is_read_off_a_template() {
        let long = CHANNELS.replace("<|eom|>", "<|end_of_message|>");
        assert!(detect(&template(&long)).is_some());
    }
}
