//! The grammar of a reply that calls tools, on the toy vocabulary: what is a
//! sentence of it and what is not, and the guide that waits for the trigger.

mod common;

use ares_api::{DsmlFormat, Interrupt, Json, Shape, Start, Structure, ToolFormat};
use ares_grammar::calls::{CallRule, Callable, ValueTypes};
use ares_grammar::{Error, Source};
use common::*;
use serde_json::{Value, json};

fn format() -> ToolFormat {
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
    }
}

/// A schema written with `json!`, as the engine's one JSON value.
fn schema(value: Value) -> Json {
    serde_json::from_value(value).unwrap()
}

fn weather() -> Json {
    schema(json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"enum": ["celsius", "fahrenheit"]},
            "where": {"$ref": "#/$defs/place"},
            "note": {"type": ["string", "null"]},
        },
        "required": ["city", "days"],
        "$defs": {"place": {"type": "object", "properties": {"lat": {"type": "number"}}, "required": ["lat"], "additionalProperties": false}},
    }))
}

struct Rule {
    parallel: bool,
    triggered: bool,
}

fn lark(rule: &Rule) -> String {
    let (weather, format) = (weather(), format());
    let tools = [
        Callable { name: "get_weather", parameters: Some(&weather) },
        Callable { name: "get", parameters: None },
    ];
    CallRule { format: &format, tools: &tools, parallel: rule.parallel, triggered: rule.triggered }
        .lark()
        .expect("a grammar")
}

/// How much of `text` the grammar takes, in bytes, and whether a reply may end
/// after it.
fn taken(toy: &Toy, lark: &str, text: &str) -> (usize, bool) {
    let mut grammar = toy.grammar(Source::Lark(lark));
    let mut cursor = grammar.start();
    let tokens = toy.tokens(text);
    let n = cursor.goto(&tokens);
    (toy.text(&tokens[..n]).len(), n == tokens.len() && cursor.accepting())
}

fn is_sentence(toy: &Toy, lark: &str, text: &str) -> bool {
    taken(toy, lark, text) == (text.len(), true)
}

fn call(name: &str, arguments: &[(&str, &str)]) -> String {
    let mut text = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in arguments {
        text.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    text + "</function>\n</tool_call>"
}

const WHOLE: Rule = Rule { parallel: true, triggered: false };

#[test]
fn a_call_in_the_format_is_a_sentence() {
    let toy = toy();
    let lark = lark(&WHOLE);
    let plain = call("get_weather", &[("city", "Köln"), ("days", "3")]);
    assert!(is_sentence(&toy, &lark, &plain), "{lark}");
    // The white space the template writes before the first call.
    assert!(is_sentence(&toy, &lark, &format!("\n\n{plain}")));
    // A tool without arguments, and one whose name starts another's.
    assert!(is_sentence(&toy, &lark, &call("get", &[])));
    // A reply does not end inside a call.
    for cut in [10, 30, plain.len() - 1] {
        let (n, ends) = taken(&toy, &lark, &plain[..cut]);
        assert_eq!((n, ends), (cut, false), "cut at {cut}");
    }
}

#[test]
fn the_name_and_the_arguments_are_the_tools() {
    let toy = toy();
    let lark = lark(&WHOLE);
    let sentence =
        |name: &str, arguments: &[(&str, &str)]| is_sentence(&toy, &lark, &call(name, arguments));
    // The required arguments in either order, then the others in any order.
    assert!(sentence("get_weather", &[("days", "3"), ("city", "Köln")]));
    assert!(sentence(
        "get_weather",
        &[("city", "Köln"), ("days", "3"), ("note", "hi"), ("unit", "fahrenheit")]
    ));
    // An optional argument may repeat, in any order, as the grammar's `(opt)*`
    // allows.
    assert!(sentence(
        "get_weather",
        &[
            ("city", "Köln"),
            ("days", "3"),
            ("unit", "celsius"),
            ("unit", "fahrenheit"),
            ("note", "hi"),
        ]
    ));
    // A required argument is missing, comes twice, or follows an optional one.
    assert!(!sentence("get_weather", &[("city", "Köln")]));
    assert!(!sentence("get_weather", &[("city", "a"), ("city", "b"), ("days", "3")]));
    assert!(!sentence("get_weather", &[("unit", "celsius"), ("city", "a"), ("days", "3")]));
    // A tool or an argument nobody offered.
    assert!(!sentence("get_time", &[]));
    assert!(!sentence("get_weather", &[("city", "a"), ("days", "3"), ("zip", "1")]));
    assert!(!sentence("get", &[("city", "a")]));
}

#[test]
fn a_value_follows_the_schema_of_its_argument() {
    let toy = toy();
    let lark = lark(&WHOLE);
    let with = |key: &str, value: &str| {
        is_sentence(
            &toy,
            &lark,
            &call("get_weather", &[("city", "Köln"), ("days", "3"), (key, value)]),
        )
    };
    // A string stands as it is: any text, tags and line breaks included.
    assert!(with("note", "two\nlines, a <b>tag</b> and \"quotes\""));
    assert!(with("note", ""));
    // A number is a JSON number of the schema's kind.
    let days = |value: &str| {
        is_sentence(&toy, &lark, &call("get_weather", &[("city", "Köln"), ("days", value)]))
    };
    assert!(days("14") && days("-2"));
    assert!(!days("three") && !days("1.5") && !days("\"3\"") && !days(""));
    // One of the strings of an enum, without quotes.
    assert!(with("unit", "fahrenheit"));
    assert!(!with("unit", "kelvin") && !with("unit", "\"celsius\""));
    // An object, through the reference into the tool's definitions.
    assert!(with("where", r#"{"lat": 50.9}"#));
    assert!(!with("where", r#"{"lat": "north"}"#) && !with("where", r#"{"lon": 1}"#));
}

/// The schemas of the arguments go through the same screen as a schema of the
/// request, in both forms a call has.
#[test]
fn a_number_the_engine_cannot_hold_is_refused_in_a_tool() {
    let parameters = schema(json!({
        "type": "object",
        "properties": {"id": {"enum": [1_234_567_890_123_456_789_i64]}},
    }));
    let tools = [Callable { name: "delete", parameters: Some(&parameters) }];
    for format in [format(), json_format()] {
        let rule = CallRule { format: &format, tools: &tools, parallel: false, triggered: false };
        let error = rule.lark().expect_err("the engine would round the number");
        assert!(
            matches!(&error, Error::Schema(m) if m.contains("1234567890123456789")),
            "{error:?}"
        );
    }
}

#[test]
fn a_string_ends_at_the_first_closing_tag() {
    let toy = toy();
    let lark = lark(&WHOLE);
    // What follows the first closing tag is the next argument or the end of
    // the call, never more of the string.
    let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\na\n</parameter>\nb";
    let (n, _) = taken(&toy, &lark, text);
    assert_eq!(n, text.len() - 1);
}

#[test]
fn calls_follow_each_other_only_when_several_are_allowed() {
    let toy = toy();
    let one = call("get", &[]);
    let two = format!("{one}\n{one}");
    let three = format!("{two}\n{one}\n");
    let many = lark(&WHOLE);
    assert!(is_sentence(&toy, &many, &two) && is_sentence(&toy, &many, &three));
    let single = lark(&Rule { parallel: false, triggered: false });
    assert!(is_sentence(&toy, &single, &one) && is_sentence(&toy, &single, &format!("{one}\n")));
    assert_eq!(taken(&toy, &single, &two), (one.len() + 1, false));
    // Nothing but calls: text after a call is refused.
    assert_eq!(taken(&toy, &many, &format!("{one}\nDone.")), (one.len() + 1, false));
    assert_eq!(taken(&toy, &many, &format!("Sure. {one}")).0, 0);
}

#[test]
fn a_triggered_grammar_starts_after_the_trigger() {
    let toy = toy();
    let lark = lark(&Rule { parallel: true, triggered: true });
    let one = call("get", &[]);
    let rest = one.strip_prefix("<tool_call>").unwrap();
    assert!(is_sentence(&toy, &lark, rest));
    assert!(is_sentence(&toy, &lark, &format!("{rest}\n{one}")));
    assert_eq!(taken(&toy, &lark, &one).0, 0);
}

#[test]
fn many_required_arguments_come_in_any_order_up_to_the_limit() {
    let toy = toy();
    let format = format();
    let tool = |count: usize| {
        let keys: Vec<String> = (0..count).map(|i| format!("k{i}")).collect();
        let properties: serde_json::Map<String, Value> =
            keys.iter().map(|k| (k.clone(), json!({"type": "integer"}))).collect();
        schema(json!({"type": "object", "properties": properties, "required": keys}))
    };
    let sentence = |count: usize, order: &[usize]| {
        let schema = tool(count);
        let tools = [Callable { name: "f", parameters: Some(&schema) }];
        let lark = CallRule { format: &format, tools: &tools, parallel: false, triggered: false }
            .lark()
            .unwrap();
        let keys: Vec<String> = order.iter().map(|i| format!("k{i}")).collect();
        let arguments: Vec<(&str, &str)> = keys.iter().map(|k| (k.as_str(), "1")).collect();
        is_sentence(&toy, &lark, &call("f", &arguments))
    };
    assert!(sentence(6, &[5, 3, 0, 1, 4, 2]) && sentence(6, &[0, 1, 2, 3, 4, 5]));
    assert!(!sentence(6, &[5, 3, 0, 1, 4]));
    // More than the limit: the order of the schema.
    assert!(sentence(7, &[0, 1, 2, 3, 4, 5, 6]));
    assert!(!sentence(7, &[1, 0, 2, 3, 4, 5, 6]));
}

#[test]
fn a_tool_that_the_format_cannot_write_is_refused() {
    let format = format();
    let rule = |tools: &[Callable<'_>]| {
        CallRule { format: &format, tools, parallel: true, triggered: true }.lark()
    };
    assert!(rule(&[]).is_err());
    assert!(rule(&[Callable { name: "a>\nb", parameters: None }]).is_err());
    let key = schema(json!({"type": "object", "properties": {"k>\n": {}}}));
    assert!(rule(&[Callable { name: "f", parameters: Some(&key) }]).is_err());
    let value =
        schema(json!({"type": "object", "properties": {"k": {"enum": ["a\n</parameter>\nb"]}}}));
    assert!(rule(&[Callable { name: "f", parameters: Some(&value) }]).is_err());
}

fn guide(toy: &Toy, triggered: bool, start: Start) -> ares_grammar::Guide {
    let structure = Structure {
        shape: Shape::Lark(lark(&Rule { parallel: true, triggered })),
        start,
        trigger: triggered.then(|| "<tool_call>".to_owned()),
        interrupt: None,
    };
    toy.compiler.guide(&structure).expect("a guide")
}

#[test]
fn a_reply_is_free_until_the_trigger_and_bound_after_it() {
    let toy = toy();
    let mut g = guide(&toy, true, Start::Reply);
    let text = toy.tokens("Let me look. <tool_cal");
    assert!(g.mask(&[], &[]).unwrap().is_none(), "free from the first token");
    assert!(g.mask(&text, &[]).unwrap().is_none(), "free inside what may be the trigger");
    // Drafts that complete the trigger: the row after them is bound.
    let rest = toy.tokens("l>");
    let mask = g.mask(&text, &rest).unwrap().expect("bound after the trigger");
    assert_eq!(allowed_tokens(&mask), vec![u32::from(b'\n')]);
    // Every draft before the grammar is admitted, and the grammar cuts the
    // first one it refuses.
    let drafts = toy.tokens("l>\n<function=put");
    assert_eq!(g.admitted(&text, &drafts).unwrap(), drafts.len() - 3);
    let mut reply = text.clone();
    reply.extend(toy.tokens("l>\n<function=get>\n</function>\n</tool_call>"));
    let mask = g.mask(&reply, &[]).unwrap().expect("bound to the end");
    let allowed = allowed_tokens(&mask);
    assert!(allowed.contains(&toy.eos) && allowed.contains(&u32::from(b'\n')), "{allowed:?}");
    assert!(!allowed.contains(&u32::from(b'D')), "no text after a call");
    // A reply that never writes the trigger stays free.
    let plain = toy.tokens("It is sunny. <tool> is not the tag.");
    assert!(g.mask(&plain, &[]).unwrap().is_none());
}

#[test]
fn the_trigger_counts_only_after_the_reasoning() {
    let toy = toy();
    let after = Start::AfterReasoning { open: None, close: "</think>".into() };
    let mut g = guide(&toy, true, after);
    let thinking = toy.tokens("I could write <tool_call> now.");
    assert!(g.mask(&thinking, &[]).unwrap().is_none());
    let mut reply = thinking.clone();
    reply.extend(toy.tokens("</think>\n\nSure."));
    assert!(g.mask(&reply, &[]).unwrap().is_none(), "the answer is free too");
    reply.extend(toy.tokens("\n\n<tool_call>"));
    let mask = g.mask(&reply, &[]).unwrap().expect("bound after the trigger");
    assert_eq!(allowed_tokens(&mask), vec![u32::from(b'\n')]);

    // A reply that may open the block itself is free from its first token, and
    // what looks like the opening tag may be the answer.
    let lead = Start::AfterReasoning { open: Some("<think>".into()), close: "</think>".into() };
    let mut g = guide(&toy, true, lead);
    assert!(g.mask(&[], &[]).unwrap().is_none());
    let answer = toy.tokens("<thi is not a tag. <tool_call>");
    assert!(g.mask(&answer, &[]).unwrap().is_some(), "the trigger in the answer binds");
    let thought = toy.tokens("<think><tool_call>");
    assert!(g.mask(&thought, &[]).unwrap().is_none(), "the trigger in the reasoning does not");
}

#[test]
fn a_reply_that_must_call_is_bound_from_the_answer_on() {
    let toy = toy();
    let after = Start::AfterReasoning { open: None, close: "</think>".into() };
    let mut g = guide(&toy, false, after);
    let reply = toy.tokens("thinking</think>");
    let mask = g.mask(&reply, &[]).unwrap().expect("bound after the reasoning");
    // The template's blank line, or the call at once; no text and no end.
    assert_eq!(
        allowed_tokens(&mask),
        vec![u32::from(b'\n'), u32::from(b' '), u32::from(b'<')]
            .into_iter()
            .chain(toy.vocab.find(b"\n\n"))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
    );
}

// A call that the model opens while it still thinks.

const MARKER: &str = "<tool_call>";

fn thinking() -> Start {
    Start::AfterReasoning { open: None, close: "</think>".into() }
}

/// The structure the server writes for a request with tools: with `auto` the
/// reply is free until the marker, with `required` it is calls from its
/// answer on, and either way the marker inside the reasoning ends it.
fn calling(toy: &Toy, required: bool, start: Start) -> ares_grammar::Guide {
    let after_marker = Shape::Lark(lark(&Rule { parallel: true, triggered: true }));
    let structure = Structure {
        shape: if required {
            Shape::Lark(lark(&Rule { parallel: true, triggered: false }))
        } else {
            after_marker.clone()
        },
        start,
        trigger: (!required).then(|| MARKER.to_owned()),
        interrupt: Some(Interrupt { text: MARKER.into(), shape: after_marker }),
    };
    toy.compiler.guide(&structure).expect("a guide")
}

/// What a reply may be bound to after `tokens`.
#[derive(Debug, PartialEq, Eq)]
enum Next {
    /// Nothing binds it.
    Free,
    /// Every token but the end.
    Unending,
    /// The rest of a call whose marker is written: a line break.
    InCall,
    /// A call from its marker on, after white space if any.
    CallOrSpace,
}

fn next(toy: &Toy, g: &mut ares_grammar::Guide, tokens: &[u32]) -> Next {
    let Some(mask) = g.mask(tokens, &[]).unwrap() else { return Next::Free };
    let allowed = allowed_tokens(&mask);
    if allowed == [u32::from(b'\n')] {
        Next::InCall
    } else if allowed.len() as u32 == toy.vocab.len() - 1 && !allowed.contains(&toy.eos) {
        Next::Unending
    } else {
        // White space, or what the marker starts with.
        assert!(allowed.contains(&u32::from(b'<')), "{allowed:?}");
        let starts_a_call = |token: &u32| {
            let piece = toy.vocab.piece(*token);
            MARKER.as_bytes().starts_with(piece) || piece.iter().all(|b| b" \n\t".contains(b))
        };
        assert!(allowed.iter().all(starts_a_call), "{allowed:?}");
        Next::CallOrSpace
    }
}

#[test]
fn the_marker_inside_the_reasoning_ends_it_and_the_call_is_bound() {
    let toy = toy_with(&[MARKER]);
    let one = call("get", &[]);
    for required in [false, true] {
        let free = if required { Next::Unending } else { Next::Free };
        let mut g = calling(&toy, required, thinking());
        let mut reply = toy.tokens("I look it up. <tool_cal is not it.\n\n");
        assert_eq!(next(&toy, &mut g, &[]), free);
        assert_eq!(next(&toy, &mut g, &reply), free, "thinking");
        reply.push(toy.token(MARKER));
        assert_eq!(next(&toy, &mut g, &reply), Next::InCall, "required: {required}");
        // The name is a tool's, as after the closing tag.
        let mut wrong = reply.clone();
        wrong.extend(toy.tokens("\n<function=get_t"));
        assert!(g.mask(&wrong, &[]).unwrap().is_none(), "no tool of that name");
        assert_eq!(g.admitted(&reply, &toy.tokens("\n<function=put")).unwrap(), 11);
        // After the call: white space, another call, the end. Not the tag
        // that closes the reasoning, and no text.
        reply.extend(toy.tokens(one.strip_prefix(MARKER).unwrap()));
        let mask = g.mask(&reply, &[]).unwrap().expect("bound to the end");
        let after = allowed_tokens(&mask);
        assert!(after.contains(&toy.eos) && after.contains(&u32::from(b'\n')), "{after:?}");
        assert!(after.contains(&u32::from(b'<')) && after.contains(&toy.token(MARKER)));
        assert!(!after.contains(&toy.token("</think>")), "the reasoning is over");
        assert!(!after.contains(&u32::from(b'D')), "no text after a call");
        let mut closing = reply.clone();
        closing.extend(toy.tokens("\n<"));
        let mask = g.mask(&closing, &[]).unwrap().expect("bound");
        assert_eq!(allowed_tokens(&mask), vec![u32::from(b't')], "only another call");
        // A second call follows by the same rule.
        reply.extend(toy.tokens(&format!("\n{one}")));
        assert!(mask_allows(&g.mask(&reply, &[]).unwrap().unwrap(), toy.eos));
    }
}

#[test]
fn the_marker_binds_however_the_tokens_cut_it() {
    // A token for every start and every end of the marker, alone and with
    // text around it.
    let mut pieces = vec![MARKER.to_owned()];
    for cut in 1..MARKER.len() {
        let (head, tail) = MARKER.split_at(cut);
        pieces.extend([
            head.to_owned(),
            tail.to_owned(),
            format!("so {head}"),
            format!("{tail}\n"),
        ]);
    }
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    let toy = toy_with(&pieces);
    for required in [false, true] {
        let free = if required { Next::Unending } else { Next::Free };
        for cut in 1..MARKER.len() {
            let (head, tail) = MARKER.split_at(cut);
            // Two tokens.
            let mut g = calling(&toy, required, thinking());
            let mut reply = toy.tokens("Now ");
            reply.push(toy.token(head));
            assert_eq!(next(&toy, &mut g, &reply), free, "cut at {cut}");
            reply.push(toy.token(tail));
            assert_eq!(next(&toy, &mut g, &reply), Next::InCall, "cut at {cut}");
            // The first with text before the marker.
            let mut g = calling(&toy, required, thinking());
            let reply = [toy.token(&format!("so {head}")), toy.token(tail)];
            assert_eq!(next(&toy, &mut g, &reply[..1]), free, "cut at {cut}");
            assert_eq!(next(&toy, &mut g, &reply), Next::InCall, "cut at {cut}");
            // The second arrives as a draft.
            let mut g = calling(&toy, required, thinking());
            let mask = g.mask(&reply[..1], &reply[1..]).unwrap().expect("bound after the draft");
            assert_eq!(allowed_tokens(&mask), vec![u32::from(b'\n')], "cut at {cut}");
            // One byte a token.
            let mut g = calling(&toy, required, thinking());
            let bytes: Vec<u32> = MARKER.bytes().map(u32::from).collect();
            assert_eq!(next(&toy, &mut g, &bytes[..bytes.len() - 1]), free);
            assert_eq!(next(&toy, &mut g, &bytes), Next::InCall);
            // A token that goes on after the marker: the rule is checked
            // from the next token on, and that token's rest is not.
            let mut g = calling(&toy, required, thinking());
            let reply = [toy.token(head), toy.token(&format!("{tail}\n"))];
            let mask = g.mask(&reply, &[]).unwrap().expect("bound");
            assert_eq!(allowed_tokens(&mask), vec![u32::from(b'\n')]);
        }
    }
}

#[test]
fn the_marker_binds_wherever_it_stands_to_the_end_of_the_reasoning() {
    // Tokens that hold the closing tag and the start of the marker.
    let mut pieces = vec![MARKER.to_owned(), format!("</think>{MARKER}")];
    for cut in 1..MARKER.len() {
        pieces.extend([format!("</think>{}", &MARKER[..cut]), MARKER[cut..].to_owned()]);
    }
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    let toy = toy_with(&pieces);
    let marker = toy.token(MARKER);
    let close = toy.token("</think>");
    let with = |before: &str, tokens: &[u32]| {
        let mut reply = toy.tokens(before);
        reply.extend(tokens);
        reply
    };
    for required in [false, true] {
        let free = if required { Next::Unending } else { Next::Free };
        let after_close = if required { Next::CallOrSpace } else { Next::Free };
        // A guide follows one reply: each of these gets its own.
        let at = |reply: &[u32]| next(&toy, &mut calling(&toy, required, thinking()), reply);
        // At the very start of the reasoning, in the middle, at its end.
        assert_eq!(at(&[marker]), Next::InCall);
        assert_eq!(at(&with("One. ", &[marker])), Next::InCall);
        assert_eq!(at(&with("One.\n", &[marker])), Next::InCall);
        // The closing tag after the marker is not the end of any reasoning:
        // the rule of the call holds, and refuses it.
        let mut g = calling(&toy, required, thinking());
        assert_eq!(g.admitted(&with("One. ", &[marker]), &[close]).unwrap(), 0);
        // What only begins like the marker is reasoning, and the closing
        // tag after it ends the reasoning as ever.
        assert_eq!(at(&with("One. <tool_call", &[])), free);
        assert_eq!(at(&with("One. <tool_call", &[close])), after_close);
        // Right after the closing tag, after the template's blank line, and
        // after text of the answer (which a reply that must call cannot write).
        assert_eq!(at(&with("One.\n", &[close])), after_close);
        assert_eq!(at(&with("One.\n", &[close, marker])), Next::InCall);
        let mut blank = with("One.\n", &[close]);
        blank.extend(toy.tokens("\n\n"));
        assert_eq!(at(&blank), after_close);
        blank.push(marker);
        assert_eq!(at(&blank), Next::InCall);
        if !required {
            let mut answer = with("One.\n", &[close]);
            answer.extend(toy.tokens("\n\nSure. <tool_cal"));
            assert_eq!(at(&answer), Next::Free);
            answer.extend(toy.tokens("l>"));
            assert_eq!(at(&answer), Next::InCall);
            // One token for the closing tag and all or a part of the marker:
            // the marker is the answer's, and it binds.
            assert_eq!(at(&with("One.", &[toy.token(&format!("</think>{MARKER}"))])), Next::InCall);
            for cut in 1..MARKER.len() {
                let head = toy.token(&format!("</think>{}", &MARKER[..cut]));
                assert_eq!(at(&with("One.", &[head])), Next::Free, "cut at {cut}");
                let tail = toy.token(&MARKER[cut..]);
                assert_eq!(at(&with("One.", &[head, tail])), Next::InCall, "cut at {cut}");
            }
        }
    }
}

#[test]
fn a_reply_that_must_call_cannot_end_while_it_thinks() {
    let toy = toy_with(&[MARKER]);
    let mut g = calling(&toy, true, thinking());
    let mut reply = Vec::new();
    for piece in ["I ", "think ", "and ", "never ", "close."] {
        reply.extend(toy.tokens(piece));
        let mask = g.mask(&reply, &[]).unwrap().expect("a mask while it thinks");
        assert!(!mask_allows(&mask, toy.eos), "no end after {piece:?}");
        assert!(mask_allows(&mask, u32::from(b'x')) && mask_allows(&mask, toy.control));
        assert!(mask_allows(&mask, toy.token(MARKER)) && mask_allows(&mask, toy.token("</think>")));
    }
    // A draft that ends the reply there is cut, with what follows it.
    assert_eq!(g.admitted(&reply, &[u32::from(b'a'), toy.eos, u32::from(b'b')]).unwrap(), 1);
    assert!(g.mask(&reply, &[u32::from(b'a'), toy.eos]).unwrap().is_none());
    // Drafts through the marker are admitted into the call, up to the first
    // one the rule refuses.
    let mut drafts = vec![u32::from(b' '), toy.token(MARKER)];
    drafts.extend(toy.tokens("\n<function=get>\n</function>\nX"));
    assert_eq!(g.admitted(&reply, &drafts).unwrap(), drafts.len() - 1);
    // With `auto` the reply may end in its reasoning, and no row of it
    // carries a mask.
    let mut g = calling(&toy, false, thinking());
    assert!(g.mask(&reply, &[]).unwrap().is_none());
    assert_eq!(g.admitted(&reply, &[toy.eos]).unwrap(), 1);
}

#[test]
fn without_an_interrupt_or_without_reasoning_nothing_changes() {
    let toy = toy_with(&[MARKER]);
    // A reply that does not think: the interrupt says nothing about it.
    let mut g = calling(&toy, true, Start::Reply);
    assert_eq!(next(&toy, &mut g, &[]), Next::CallOrSpace);
    let mut g = calling(&toy, false, Start::Reply);
    assert_eq!(next(&toy, &mut g, &toy.tokens("Sure.")), Next::Free);
    assert_eq!(next(&toy, &mut g, &toy.tokens("Sure. <tool_call>")), Next::InCall);
    // A reply that may open its reasoning itself: the marker ends it too.
    let lead = Start::AfterReasoning { open: Some("<think>".into()), close: "</think>".into() };
    let at = |required: bool, text: &str| {
        next(&toy, &mut calling(&toy, required, lead.clone()), &toy.tokens(text))
    };
    assert_eq!(at(false, "<think>so <tool_call>"), Next::InCall);
    assert_eq!(at(false, "<tool_call>"), Next::InCall, "no reasoning");
    assert_eq!(at(true, "<think>so "), Next::Unending);
    assert_eq!(at(true, "<think>so <tool_call>"), Next::InCall);
    // An interrupt whose text is empty is refused.
    let shape = Shape::Lark(lark(&WHOLE));
    let empty = Structure {
        shape: shape.clone(),
        start: thinking(),
        trigger: None,
        interrupt: Some(Interrupt { text: String::new(), shape }),
    };
    assert!(toy.compiler.guide(&empty).is_err());
}

#[test]
fn a_string_follows_the_pattern_the_format_and_the_lengths_of_its_schema() {
    let toy = toy();
    let format = format();
    let schema: Json = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "code": {"type": "string", "pattern": "^[A-Z]{2}[0-9]+$"},
            "word": {"type": "string", "pattern": "ab"},
            "short": {"type": "string", "minLength": 2, "maxLength": 4},
            "day": {"$ref": "#/$defs/day"},
            "free": {"type": "string"},
        },
        "$defs": {"day": {"type": "string", "format": "date"}},
    }))
    .unwrap();
    let tools = [Callable { name: "f", parameters: Some(&schema) }];
    let lark = CallRule { format: &format, tools: &tools, parallel: false, triggered: false }
        .lark()
        .expect("a grammar");
    let with = |key: &str, value: &str| is_sentence(&toy, &lark, &call("f", &[(key, value)]));
    // An anchored pattern holds for the whole value.
    assert!(with("code", "DE42") && with("code", "AB1"));
    assert!(!with("code", "de42") && !with("code", "DE") && !with("code", "xDE42"));
    // A pattern without anchors is found anywhere in it.
    assert!(with("word", "ab") && with("word", "a cab b") && !with("word", "a b"));
    // The lengths count characters, not bytes.
    assert!(with("short", "ab") && with("short", "äöüß") && with("short", "x\ny"));
    assert!(!with("short", "a") && !with("short", "abcde"));
    // A format, through a reference into the definitions.
    assert!(with("day", "2026-11-29") && !with("day", "29.11.2026") && !with("day", "2026-13-01"));
    // A string without rules is any text, as before.
    assert!(with("free", "") && with("free", "a <b>tag</b>"));
    // The value ends at the first closing tag, rules or not: what follows the
    // tag is never more of the value.
    let text = "<tool_call>\n<function=f>\n<parameter=short>\nab\n</parameter>\nc";
    assert_eq!(taken(&toy, &lark, text).0, text.len() - 1);
    // A rule that makes no sense is refused with the tool.
    let bad: Json = serde_json::from_value(
        json!({"properties": {"s": {"type": "string", "minLength": 3, "maxLength": 1}}}),
    )
    .unwrap();
    let tools = [Callable { name: "f", parameters: Some(&bad) }];
    assert!(
        CallRule { format: &format, tools: &tools, parallel: false, triggered: false }
            .lark()
            .is_err()
    );
}

#[test]
fn a_pattern_holds_a_raw_string_as_the_json_compiler_holds_a_quoted_one() {
    // The same pattern, as the rule of a raw string argument and as the
    // schema of a reply (a quoted string): the same values pass, and a
    // pattern one refuses the other refuses too. Anchors inside groups and
    // alternations count where they stand at an edge of the pattern.
    let toy = toy();
    let format = format();
    let patterns = [
        "(^a|b)c",
        "a|^b",
        "^(a|b)$",
        "(a$|b)",
        "((^a))b",
        "^a|b$",
        "(^a|b)(c|d$)",
        "ab",
        "^ab$",
        "(a|b)+",
        "x(^a)",
        "a\\bc",
        "(^a)*",
    ];
    let values =
        ["", "a", "b", "c", "ab", "ac", "bc", "xac", "xbc", "acx", "bd", "xbd", "bdx", "aab"];
    for pattern in patterns {
        let string = json!({"type": "string", "pattern": pattern});
        let schema: Json =
            serde_json::from_value(json!({"type": "object", "properties": {"s": string}})).unwrap();
        let tools = [Callable { name: "f", parameters: Some(&schema) }];
        let raw =
            CallRule { format: &format, tools: &tools, parallel: false, triggered: false }.lark();
        let quoted = toy.compiler.compile(Source::JsonSchema(&string.to_string()));
        assert_eq!(raw.is_ok(), quoted.is_ok(), "{pattern:?}: {:?}", raw.as_ref().err());
        let (Ok(lark), Ok(mut quoted)) = (raw, quoted) else { continue };
        for value in values {
            assert_eq!(
                is_sentence(&toy, &lark, &call("f", &[("s", value)])),
                accepts(&toy, &mut quoted, &format!("\"{value}\"")),
                "{pattern:?} on {value:?}"
            );
        }
    }
}

#[test]
fn random_strings_are_sentences_exactly_when_they_follow_the_rules() {
    // A property test: strings of an alphabet with the pieces of the closing
    // tag, against what the rules say, checked by hand.
    let toy = toy();
    let format = format();
    let schema: Json = serde_json::from_value(json!({
        "type": "object",
        "properties": {"s": {"type": "string", "pattern": "^[a<]*b", "minLength": 1, "maxLength": 6}},
    }))
    .unwrap();
    let tools = [Callable { name: "f", parameters: Some(&schema) }];
    let lark = CallRule { format: &format, tools: &tools, parallel: false, triggered: false }
        .lark()
        .unwrap();
    let alphabet = ["a", "b", "<", "\n", "</parameter>", "é"];
    let mut seed = 0x5eed_u64;
    for _ in 0..300 {
        let mut value = String::new();
        let n = {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % 6
        };
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            value.push_str(alphabet[(seed >> 33) as usize % alphabet.len()]);
        }
        let chars = value.chars().count();
        let prefix = value.trim_start_matches(['a', '<']);
        // The first closing tag after the value is the one the format writes.
        let first = format!("{value}\n</parameter>\n").find("\n</parameter>\n");
        let follows =
            prefix.starts_with('b') && (1..=6).contains(&chars) && first == Some(value.len());
        let text = call("f", &[("s", &value)]);
        assert_eq!(is_sentence(&toy, &lark, &text), follows, "{value:?}");
    }
}

fn json_format() -> ToolFormat {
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
    }
}

fn json_lark(rule: &Rule) -> String {
    let (weather, format) = (weather(), json_format());
    let tools = [
        Callable { name: "get_weather", parameters: Some(&weather) },
        Callable { name: "get", parameters: None },
    ];
    CallRule { format: &format, tools: &tools, parallel: rule.parallel, triggered: rule.triggered }
        .lark()
        .expect("a grammar")
}

fn json_call(name: &str, arguments: &str) -> String {
    format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {arguments}}}\n</tool_call>")
}

#[test]
fn a_call_as_a_json_object_is_a_sentence_when_its_arguments_are_the_tools() {
    let toy = toy();
    let lark = json_lark(&WHOLE);
    let sentence =
        |name: &str, arguments: &str| is_sentence(&toy, &lark, &json_call(name, arguments));
    assert!(sentence("get_weather", r#"{"city": "Köln", "days": 3}"#));
    assert!(sentence("get_weather", r#"{"city": "Köln", "days": 3, "unit": "celsius"}"#));
    assert!(sentence("get_weather", r#"{"city": "a", "days": 3, "where": {"lat": 50.5}}"#));
    // A tool with no schema takes no arguments, and a name that starts another's is a name.
    assert!(sentence("get", "{}"));
    assert!(!sentence("get", r#"{"city": "a"}"#));
    // What the schema does not allow: a missing argument, a wrong type, a value outside the
    // enum, a property nobody offered, a tool nobody offered.
    assert!(!sentence("get_weather", r#"{"city": "a"}"#));
    assert!(!sentence("get_weather", r#"{"city": "a", "days": "three"}"#));
    assert!(!sentence("get_weather", r#"{"city": "a", "days": 3, "unit": "kelvin"}"#));
    assert!(!sentence("get_weather", r#"{"city": "a", "days": 3, "zip": 1}"#));
    assert!(!sentence("get_time", "{}"));
    // The white space the template writes before the first call, and several calls.
    let plain = json_call("get", "{}");
    assert!(is_sentence(&toy, &lark, &format!("\n{plain}\n{plain}")));
    // A reply does not end inside a call.
    let long = json_call("get_weather", r#"{"city": "Köln", "days": 3}"#);
    for cut in [10, 30, long.len() - 1] {
        assert_eq!(taken(&toy, &lark, &long[..cut]), (cut, false), "cut at {cut}");
    }
    // A single call, after the trigger.
    let single = json_lark(&Rule { parallel: false, triggered: true });
    let after = &json_call("get", "{}")["<tool_call>".len()..];
    assert!(is_sentence(&toy, &single, after));
    assert!(!is_sentence(&toy, &single, &format!("{after}\n{}", json_call("get", "{}"))));
}

#[test]
fn a_tool_that_the_json_form_cannot_write_is_refused() {
    let format = json_format();
    let rule = |name: &str| {
        let tools = [Callable { name, parameters: None }];
        CallRule { format: &format, tools: &tools, parallel: true, triggered: true }.lark()
    };
    assert!(rule("get_weather").is_ok());
    assert!(rule("a\"b").is_err());
    assert!(rule("a\\b").is_err());
    assert!(rule("a\nb").is_err());
}

/// Mistral's form: the arguments are one JSON object that ends the call.
fn open_json_format() -> ToolFormat {
    ToolFormat {
        call_open: "[TOOL_CALLS]".into(),
        name_close: "[ARGS]".into(),
        param_open: String::new(),
        key_close: String::new(),
        param_close: String::new(),
        call_close: String::new(),
        before_calls: String::new(),
        between_calls: String::new(),
        dsml: None,
    }
}

fn open_json_lark(rule: &Rule) -> String {
    let (weather, format) = (weather(), open_json_format());
    let tools = [
        Callable { name: "get_weather", parameters: Some(&weather) },
        Callable { name: "get", parameters: None },
    ];
    CallRule { format: &format, tools: &tools, parallel: rule.parallel, triggered: rule.triggered }
        .lark()
        .expect("a grammar")
}

fn open_json_call(name: &str, arguments: &str) -> String {
    format!("[TOOL_CALLS]{name}[ARGS]{arguments}")
}

#[test]
fn a_call_without_an_end_ends_with_its_json_object() {
    let toy = toy();
    let lark = open_json_lark(&WHOLE);
    // The rule of a call has no empty literal behind its body.
    for line in lark.lines().filter(|line| line.starts_with('b')) {
        assert!(!line.trim_end().ends_with("\"\""), "{line}");
    }
    let sentence =
        |name: &str, arguments: &str| is_sentence(&toy, &lark, &open_json_call(name, arguments));
    assert!(sentence("get_weather", r#"{"city": "Köln", "days": 3}"#));
    // A call with nested objects and brackets in strings.
    assert!(sentence(
        "get_weather",
        r#"{"city": "Köln ]}[ {\"", "days": 3, "where": {"lat": 50.5}}"#
    ));
    // Two calls one behind the other without anything between.
    let first = open_json_call("get_weather", r#"{"city": "Köln", "days": 3}"#);
    let second = open_json_call("get", "{}");
    assert!(is_sentence(&toy, &lark, &format!("{first}{second}")));
    // What the schema does not allow: an unknown tool, a missing argument, a
    // wrong type, a property nobody offered.
    assert!(!sentence("get_time", "{}"));
    assert!(!sentence("get_weather", r#"{"city": "a"}"#));
    assert!(!sentence("get_weather", r#"{"city": "a", "days": "three"}"#));
    assert!(!sentence("get_weather", r#"{"city": "a", "days": 3, "zip": 1}"#));
    assert!(!sentence("get", r#"{"city": "a"}"#));
    // A call cut inside its object.
    let long = open_json_call("get_weather", r#"{"city": "Köln", "days": 3}"#);
    for cut in [long.find("\"days\"").unwrap() + 2, long.len() - 1] {
        assert_eq!(taken(&toy, &lark, &long[..cut]), (cut, false), "cut at {cut}");
    }
    // Text behind the object is no part of the call.
    assert!(!is_sentence(&toy, &lark, &format!("{long} done")));
    assert!(!is_sentence(&toy, &lark, &format!("{long}}}")));
    // A single call, after the trigger: the text starts at the name.
    let single = open_json_lark(&Rule { parallel: false, triggered: true });
    let after = &open_json_call("get", "{}")["[TOOL_CALLS]".len()..];
    assert!(is_sentence(&toy, &single, after));
    assert!(!is_sentence(&toy, &single, &open_json_call("get", "{}")));
    // With one call allowed a second one is refused.
    assert!(!is_sentence(&toy, &single, &format!("{after}{}", open_json_call("get", "{}"))));
    let whole_single = open_json_lark(&Rule { parallel: false, triggered: false });
    assert!(is_sentence(&toy, &whole_single, &open_json_call("get", "{}")));
    assert!(!is_sentence(&toy, &whole_single, &format!("{first}{second}")));
}

#[test]
fn a_counted_string_has_the_masks_of_its_bounds_far_from_them_and_near_them() {
    // The grammar without a string's upper bound makes the masks far from it
    // (the engine caches those); near it, and wherever it is not sure, the
    // exact grammar's. Whichever makes a mask, it is the exact mask.
    let tags = ["</parameter>", "<parameter=", "</function>", "</tool_call>", "<function="];
    let toy = toy_with(&tags);
    let format = format();
    for (min, max) in [(0, 40), (1, 40), (5, 40), (0, 24), (3, 100)] {
        let schema: Json = serde_json::from_value(json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "s": {"type": "string", "minLength": min, "maxLength": max},
            },
            "required": ["path", "s"],
        }))
        .unwrap();
        let tools = [Callable { name: "f", parameters: Some(&schema) }];
        let lark = CallRule { format: &format, tools: &tools, parallel: true, triggered: false }
            .lark()
            .unwrap();
        let mut grammar = toy.grammar(Source::Lark(&lark));
        let head = "<tool_call>\n<function=f>\n<parameter=path>\nx\n</parameter>\n<parameter=s>\n";
        // Texts along and past the bound: a letter run, the tag's pieces, and
        // a line break and a multi-byte character here and there.
        let fillers = ["a", "falsetrue", "ab<", "x\n", "é", "</param", "abc xyz "];
        for filler in fillers {
            let mut value = String::new();
            while value.chars().count() < max + 3 {
                value.push_str(filler);
            }
            let mut twin = grammar.start();
            let mut exact = grammar.start_exact();
            let mut walked = 0;
            for end in 0..=value.len() {
                if !value.is_char_boundary(end) {
                    continue;
                }
                let text = format!("{head}{}", &value[..end]);
                let chars = value[..end].chars().count();
                let toks = toy.tokens(&text);
                let (a, b) = (twin.goto(&toks), exact.goto(&toks));
                assert_eq!(a, b, "{filler:?} {min}..{max} after {chars} characters");
                if a < toks.len() {
                    break;
                }
                assert_eq!(
                    twin.mask().unwrap(),
                    exact.mask().unwrap(),
                    "{filler:?} {min}..{max} after {chars} characters"
                );
                walked += 1;
            }
            assert!(walked > max, "{filler:?} {min}..{max}: only {walked} steps");
            assert!(
                twin.masks_without_bounds() > 0,
                "{filler:?} {min}..{max}: no mask came from the grammar without bounds"
            );
            assert_eq!(exact.masks_without_bounds(), 0);
        }
    }
}

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

fn dsml_format() -> ToolFormat {
    let calls_open = format!("<{DSML} calls>");
    let calls_close = format!("</{DSML} calls>");
    let invoke_open = format!("<{DSML} invoke name=\"");
    let invoke_close = format!("</{DSML} invoke>");
    let param_open = format!("<{DSML} parameter name=\"");
    let param_close = format!("</{DSML} parameter>");
    ToolFormat {
        call_open: format!("{calls_open}\n{invoke_open}"),
        name_close: "\">\n".into(),
        param_open: param_open.clone(),
        key_close: "\" string=\"true\">".into(),
        param_close: format!("{param_close}\n"),
        call_close: format!("{invoke_close}\n{calls_close}"),
        before_calls: "\n\n".into(),
        between_calls: "\n".into(),
        dsml: Some(DsmlFormat {
            before_calls: "\n\n".into(),
            calls_open,
            calls_gap: "\n".into(),
            between_calls: "\n".into(),
            before_calls_close: "\n".into(),
            calls_close,
            invoke_open,
            name_close: "\">".into(),
            invoke_gap: "\n".into(),
            invoke_close,
            param_open,
            key_close: "\" string=\"".into(),
            string_value: "true".into(),
            json_value: "false".into(),
            value_open: "\">".into(),
            param_close,
            between_params: "\n".into(),
        }),
    }
}

fn dsml_call(name: &str, arguments: &[(&str, &str, bool)]) -> String {
    let mut text = format!("<{DSML} calls>\n<{DSML} invoke name=\"{name}\">\n");
    for (at, (key, value, is_string)) in arguments.iter().enumerate() {
        if at > 0 {
            text.push('\n');
        }
        text.push_str(&format!(
            "<{DSML} parameter name=\"{key}\" string=\"{}\">{value}</{DSML} parameter>",
            if *is_string { "true" } else { "false" }
        ));
    }
    text.push_str(&format!("\n</{DSML} invoke>\n</{DSML} calls>"));
    text
}

fn dsml_lark(rule: &Rule) -> String {
    let (weather, format) = (weather(), dsml_format());
    let tools = [
        Callable { name: "get_weather", parameters: Some(&weather) },
        Callable { name: "get", parameters: None },
    ];
    CallRule { format: &format, tools: &tools, parallel: rule.parallel, triggered: rule.triggered }
        .lark()
        .expect("a grammar")
}

#[test]
fn a_dsml_call_is_a_sentence_with_typed_arguments() {
    let toy = toy();
    let lark = dsml_lark(&WHOLE);
    let plain = dsml_call(
        "get_weather",
        &[
            ("city", "Köln", true),
            ("days", "3", false),
            ("where", r#"{"lat": 50.9}"#, false),
            ("note", "hi", true),
        ],
    );
    assert!(is_sentence(&toy, &lark, &plain), "{lark}");
    assert!(is_sentence(&toy, &lark, &format!("\n\n{plain}")));
    assert!(is_sentence(&toy, &dsml_lark(&WHOLE), &dsml_call("get", &[])));
    let lark = dsml_lark(&Rule { parallel: true, triggered: true });
    let after = plain.strip_prefix(&format!("<{DSML} calls>")).expect("the block opens the call");
    assert!(is_sentence(&toy, &lark, after), "{lark}");
    assert!(!is_sentence(&toy, &lark, &plain));
    assert!(taken(&toy, &lark, &plain).0 < plain.len());
}

#[test]
fn a_dsml_argument_has_the_type_its_schema_names() {
    let toy = toy();
    let lark = dsml_lark(&WHOLE);
    let whole = |arguments: &[(&str, &str, bool)]| {
        is_sentence(&toy, &lark, &dsml_call("get_weather", arguments))
    };
    let with = |key: &str, value: &str, is_string: bool| {
        whole(&[("city", "Köln", true), ("days", "3", false), (key, value, is_string)])
    };
    assert!(whole(&[("city", "any text <b>", true), ("days", "3", false)]));
    assert!(!whole(&[("city", "any text", false), ("days", "3", false)]));
    assert!(whole(&[("city", "Köln", true), ("days", "14", false)]));
    assert!(!whole(&[("city", "Köln", true), ("days", "14", true)]));
    assert!(!whole(&[("city", "Köln", true), ("days", "three", false)]));
    assert!(with("unit", "fahrenheit", true));
    assert!(!with("unit", "kelvin", true) && !with("unit", "\"celsius\"", true));
    assert!(with("where", r#"{"lat": 50.9}"#, false));
    assert!(!with("where", "north", false));
    assert!(with("note", "text", true) && with("note", "null", false));
}

#[test]
fn dsml_calls_follow_each_other_only_when_several_are_allowed() {
    let toy = toy();
    let open = format!("<{DSML} calls>\n");
    let close = format!("\n</{DSML} calls>");
    let one = dsml_call("get", &[]);
    let inner = one.strip_prefix(&open).unwrap().strip_suffix(&close).unwrap();
    let two = format!("{open}{inner}\n{inner}{close}");
    let many = dsml_lark(&WHOLE);
    assert!(is_sentence(&toy, &many, &two));
    let single = dsml_lark(&Rule { parallel: false, triggered: false });
    assert!(is_sentence(&toy, &single, &one));
    let (n, ends) = taken(&toy, &single, &two);
    assert!(n < two.len() && !ends);
    assert!(taken(&toy, &many, &format!("{one}\nDone.")).0 < one.len() + 5);
}

#[test]
fn a_tool_that_the_dsml_form_cannot_write_is_refused() {
    let format = dsml_format();
    let rule = |name: &str, schema: Option<&Json>| {
        let tools = [Callable { name, parameters: schema }];
        CallRule { format: &format, tools: &tools, parallel: true, triggered: true }.lark()
    };
    assert!(rule("get_weather", None).is_ok());
    assert!(rule("a\"b", None).is_err());
    assert!(rule("a\nb", None).is_err());
    let key = schema(json!({"type": "object", "properties": {"a\"b": {}}}));
    assert!(rule("f", Some(&key)).is_err());
    let value = schema(
        json!({"type": "object", "properties": {"k": {"enum": ["a\n</\u{ff5c}DSML\u{ff5c} parameter>\nb"]}}}),
    );
    assert!(rule("f", Some(&value)).is_err());
}

#[test]
fn a_dsml_json_value_may_hold_the_closing_tag_inside_a_string() {
    let toy = toy();
    let tool_schema = schema(json!({
        "type": "object",
        "properties": {"cfg": {"type": ["array", "object"]}},
        "required": ["cfg"],
    }));
    let tools = [Callable { name: "f", parameters: Some(&tool_schema) }];
    let format = dsml_format();
    let lark = CallRule { format: &format, tools: &tools, parallel: true, triggered: false }
        .lark()
        .expect("a grammar");
    let tag = format!("</{DSML} parameter>");
    for value in [
        format!(r#"["x{tag}y"]"#),
        format!(r#"{{"s": "a", "n": 1, "arr": ["x{tag}y"]}}"#),
        format!(r#"{{"s": "say \"{tag}\" now"}}"#),
        format!(r#"{{"k{tag}v": 1}}"#),
    ] {
        let call = dsml_call("f", &[("cfg", value.as_str(), false)]);
        assert!(is_sentence(&toy, &lark, &call), "{value}\n{lark}");
    }
}

/// The grammar of calls of one tool `t` whose arguments have the schema `parameters`.
fn grammar_of(parameters: &Json) -> Result<String, Error> {
    let format = format();
    let tools = [Callable { name: "t", parameters: Some(parameters) }];
    CallRule { format: &format, tools: &tools, parallel: true, triggered: false }.lark()
}

/// An argument `key` of a tool with the schema `parameters`, and values of it that are and are
/// not sentences.
struct Held {
    parameters: Value,
    key: &'static str,
    are: &'static [&'static str],
    are_not: &'static [&'static str],
}

impl Held {
    fn check(self) {
        let toy = toy();
        let lark = grammar_of(&schema(self.parameters)).expect("a grammar");
        // The one argument any of the tools requires.
        let before = if lark.contains("<parameter=n>") { &[("n", "1")][..] } else { &[] };
        let sentence =
            |value| is_sentence(&toy, &lark, &call("t", &[before, &[(self.key, value)]].concat()));
        for value in self.are {
            assert!(sentence(value), "{value}\n{lark}");
        }
        for value in self.are_not {
            assert!(!sentence(value), "{value}\n{lark}");
        }
    }
}

/// An object with the number `x` alone, and `more` members of its schema.
fn point(more: Value) -> Value {
    let mut point = json!({
        "type": "object",
        "properties": {"x": {"type": "number"}},
        "required": ["x"],
        "additionalProperties": false,
    });
    point.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    point
}

/// A list of what `reference` names.
fn list_of(reference: &str) -> Value {
    json!({"type": "array", "items": {"$ref": reference}})
}

const POINTS: &[&str] = &[r#"[{"x": 1}]"#];
const NO_POINTS: &[&str] = &[r#"[{"y": 1}]"#, r#"["x"]"#];

/// A reference names a place in the whole schema of the tool, wherever that is: a schema
/// that generators write once and name where it comes again (`#/properties/from`), the
/// tool's own (`#`), and definitions under any name, also beside definitions of the
/// argument's own. Until 2026-12-26 only `$defs` and `definitions` were found: the other
/// references refused the request, and `#` was the argument in place of the tool.
#[test]
fn a_reference_names_a_place_in_the_schema_of_the_tool() {
    let point = point(json!({}));
    let cases = [
        Held {
            parameters: json!({"properties": {"from": point, "to": {"$ref": "#/properties/from"}}}),
            key: "to",
            are: &[r#"{"x": 1}"#],
            are_not: &[r#"{"y": 1}"#, "3"],
        },
        Held {
            parameters: json!({"properties": {"from": point, "path": list_of("#/properties/from")}}),
            key: "path",
            are: &[r#"[{"x": 1}, {"x": 2}]"#, "[]"],
            are_not: &["[1]"],
        },
        Held {
            parameters: json!({
                "$id": "https://example.org/tool",
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "properties": {"n": {"type": "integer"}, "child": {"$ref": "#"}},
                "required": ["n"],
                "additionalProperties": false,
            }),
            key: "child",
            are: &[r#"{"n": 1}"#, r#"{"n": 1, "child": {"n": 2}}"#],
            are_not: &[r#"{"child": {"n": 2}}"#, r#"{"m": 1}"#],
        },
        Held {
            parameters: json!({
                "properties": {"a": {"$ref": "#/components/schemas/a~1b%20c"}},
                "components": {"schemas": {"a/b c": point}},
            }),
            key: "a",
            are: &[r#"{"x": 1}"#],
            are_not: &[r#"{"y": 1}"#],
        },
        Held {
            parameters: json!({
                "properties": {"a": {
                    "type": "object",
                    "properties": {"q": {"$ref": "#/$defs/list"}},
                    "additionalProperties": false,
                    "$defs": {"other": {"type": "string"}},
                }},
                "$defs": {"list": list_of("#/$defs/point"), "point": point},
            }),
            key: "a",
            are: &[r#"{"q": [{"x": 1}]}"#],
            are_not: &[r#"{"q": [{"y": 1}]}"#],
        },
        // An argument that was a document of its own, and another that refers to it.
        Held {
            parameters: json!({"properties": {
                "a": {"type": "array", "items": {"$ref": "#/$defs/p"}, "$defs": {"p": point}},
                "b": list_of("#/properties/a"),
            }}),
            key: "b",
            are: &[r#"[[{"x": 1}]]"#],
            are_not: &[r#"[[{"y": 1}]]"#],
        },
        // A name that looks like a reference is a name, and a constant is a value.
        Held {
            parameters: json!({"properties": {"a": {
                "type": "object",
                "properties": {
                    "$ref": {"type": "integer"},
                    "k": {"const": {"$ref": "#/properties/a"}},
                },
                "additionalProperties": false,
            }}}),
            key: "a",
            are: &[r##"{"$ref": 1, "k": {"$ref": "#/properties/a"}}"##],
            are_not: &[r#"{"$ref": "x"}"#],
        },
    ];
    cases.into_iter().for_each(Held::check);
}

/// A reference may name a schema by its `$id`, whole or relative to the one around it, or by its
/// `$anchor`, in the definitions of the tool and in an argument's own.
#[test]
fn a_reference_names_a_schema_by_its_address_or_its_anchor() {
    let in_tool = |reference: &str, names: Value| json!({"properties": {"a": list_of(reference)}, "$defs": {"p": point(names)}});
    let in_argument = |reference: &str, id: Value, names: Value| {
        let mut argument = list_of(reference);
        argument["$defs"] = json!({"p": point(names)});
        argument.as_object_mut().unwrap().extend(id.as_object().unwrap().clone());
        json!({"properties": {"a": argument}})
    };
    let id = "https://example.org/point";
    let mut tool = in_tool("https://example.org/tool#/$defs/p", json!({}));
    tool["$id"] = json!("https://example.org/tool");
    let cases = [
        in_tool("#point", json!({"$anchor": "point"})),
        in_tool(id, json!({"$id": id})),
        in_tool("/point", json!({"$id": "/point"})),
        in_tool("point", json!({"$id": "point"})),
        tool,
        in_argument("#point", json!({}), json!({"$anchor": "point"})),
        in_argument(
            "https://example.org/a#/$defs/p",
            json!({"$id": "https://example.org/a"}),
            json!({}),
        ),
        in_argument("point", json!({"$id": "https://example.org/a"}), json!({"$id": id})),
    ];
    for parameters in cases {
        Held { parameters, key: "a", are: POINTS, are_not: NO_POINTS }.check();
    }
}

/// An argument may name itself by its address, and a reference may name a `$dynamicAnchor`.
#[test]
fn an_argument_names_itself_by_its_address() {
    Held {
        parameters: json!({"properties": {"a": {
            "$id": "T0",
            "type": "object",
            "properties": {"n": {"type": "array", "items": {"$ref": "T0"}}},
            "required": ["n"],
            "additionalProperties": false,
        }}}),
        key: "a",
        are: &[r#"{"n": []}"#, r#"{"n": [{"n": []}]}"#],
        are_not: &[r#"{"n": [1]}"#, r#"{"n": [{}]}"#],
    }
    .check();
    Held {
        parameters: json!({
            "properties": {"a": list_of("#point")},
            "$defs": {"p": point(json!({"$dynamicAnchor": "point"}))},
        }),
        key: "a",
        are: POINTS,
        are_not: NO_POINTS,
    }
    .check();
}

/// The copies of what an argument reaches are numbered. A reference that names nothing is
/// refused in every spelling, also when its name is the number of a copy, or an anchor that
/// stands in a schema with an address of its own.
#[test]
fn a_reference_that_names_nothing_is_refused() {
    let toy = toy();
    for reference in [
        "#/$defs/0",
        "#/$defs/1",
        "#/$defs/gone",
        "#/%24defs/0",
        "/#/$defs/0",
        "json-schema:///#/$defs/0",
        "JSON-SCHEMA:///x/..#/%24defs/0",
        "other#/$defs/0",
        "#gone",
        "#inside",
        "gone",
        "https://example.org/gone#/$defs/0",
        "not an address",
    ] {
        let parameters = schema(json!({
            "properties": {"a": {
                "type": "object",
                "properties": {
                    "p": {"$ref": "#/$defs/p"},
                    "q": {"$ref": "#/$defs/q"},
                    "other": {"$ref": "other"},
                    "gone": {"$ref": reference},
                },
            }},
            "$defs": {
                "p": point(json!({})),
                "q": {"type": "integer"},
                "other": {"$id": "other", "items": {"$anchor": "inside", "type": "integer"}},
            },
        }));
        let lark = grammar_of(&parameters).expect("a grammar");
        assert!(toy.compiler.compile(Source::Lark(&lark)).is_err(), "{reference}\n{lark}");
    }
}

/// The document that has no address is `json-schema:///` to the engine. A reference may write
/// that out, and may name a dialect, which the engine knows.
#[test]
fn a_reference_may_write_out_the_address_of_the_document() {
    for reference in ["json-schema:///#/$defs/p", "/#/$defs/p", "/#point"] {
        let definitions = json!({"p": point(json!({"$anchor": "point"}))});
        let mut own = list_of(reference);
        own["$defs"] = definitions.clone();
        for parameters in [
            json!({"properties": {"a": list_of(reference)}, "$defs": definitions}),
            json!({"properties": {"a": own}}),
        ] {
            Held { parameters, key: "a", are: POINTS, are_not: NO_POINTS }.check();
        }
    }
    Held {
        parameters: json!({"properties": {"a": list_of("http://json-schema.org/draft-07/schema#")}}),
        key: "a",
        are: &[r#"[{"type": "string"}]"#],
        are_not: &["[1]"],
    }
    .check();
}

/// An argument may be written in an older dialect than the tool. Draft 4 calls the address `id`.
#[test]
fn an_argument_keeps_its_dialect() {
    let draft_4 = "http://json-schema.org/draft-04/schema#";
    let named = |id: &str| json!({"p": point(json!({"id": id}))});
    let mut cases = Vec::new();
    for (id, reference) in [
        ("point", "point"),
        ("#point", "#point"),
        ("https://example.org/point", "https://example.org/point"),
    ] {
        let mut argument = list_of(reference);
        argument["$schema"] = json!(draft_4);
        argument["definitions"] = named(id);
        cases.push(json!({"properties": {"a": argument}}));
        cases.push(json!({
            "$schema": draft_4,
            "properties": {"a": list_of(reference)},
            "definitions": named(id),
        }));
    }
    let mut own = list_of("#/definitions/p");
    own["$schema"] = json!(draft_4);
    own["id"] = json!("https://example.org/a");
    own["definitions"] = named("point");
    cases.push(json!({"properties": {"a": own}, "definitions": {"p": {"type": "string"}}}));
    // The engine finds a schema by the newer `$id` in any dialect.
    cases.push(json!({
        "properties": {"a": list_of("point")},
        "$defs": {"p": point(json!({"$schema": draft_4, "$id": "point"}))},
    }));
    for parameters in cases {
        Held { parameters, key: "a", are: POINTS, are_not: NO_POINTS }.check();
    }
    // `prefixItems` came with 2020-12: it says nothing in an older dialect. One that nobody knows
    // is the newest one.
    let (tuples, lists): (&[&str], &[&str]) = (&["[1, true]", "[1]"], &["[true, false]", "[true]"]);
    for (dialect, are, are_not) in [
        ("http://json-schema.org/draft-07/schema#", lists, tuples),
        ("https://example.org/dialect", tuples, lists),
    ] {
        let parameters = json!({
            "properties": {"a": {
                "$schema": dialect,
                "type": "array",
                "prefixItems": [{"$ref": "#/$defs/first"}],
                "items": {"$ref": "#/$defs/rest"},
            }},
            "$defs": {"first": {"type": "integer"}, "rest": {"type": "boolean"}},
        });
        Held { parameters, key: "a", are, are_not }.check();
    }
}

/// What a schema says to its readers alone is not copied, so long descriptions do not fill the
/// room of the tools.
#[test]
fn descriptions_are_not_copied() {
    let words = "x".repeat(30_000);
    let told = |more: Value| {
        let mut told = point(json!({
            "title": words, "description": words, "$comment": words, "examples": [words],
            "default": {"x": words},
        }));
        told["properties"]["description"] = json!({"type": "integer"});
        told.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        told
    };
    let mut properties = serde_json::Map::new();
    for at in 0..600 {
        properties.insert(format!("a{at}"), list_of("#/$defs/p"));
    }
    let parameters = json!({"properties": properties, "$defs": {"p": told(json!({}))}});
    let lark = grammar_of(&schema(parameters)).expect("a grammar");
    assert!(lark.len() < 600 * 1000, "{}", lark.len());
    Held {
        parameters: json!({"properties": {"a": list_of("#/$defs/p")}, "$defs": {"p": told(json!({}))}}),
        key: "a",
        are: &[r#"[{"x": 1, "description": 2}]"#],
        are_not: &[r#"[{"x": 1, "description": "y"}]"#, r#"[{"description": 2}]"#],
    }
    .check();
}

/// Inside a schema with an `$id` of its own, `#` is that schema: a definition of the same name
/// in the tool is another one. An `$id` that is no address changes nothing.
#[test]
fn a_reference_starts_at_the_nearest_schema_with_an_address() {
    let text = json!({"type": "string"});
    let own = json!({
        "$id": "https://example.org/a",
        "type": "array",
        "items": {"$ref": "#/$defs/p"},
        "$defs": {"p": point(json!({}))},
    });
    let mut no_address = list_of("#/$defs/p");
    no_address["$id"] = json!("not an address");
    let cases = [
        json!({"properties": {"a": own}, "$defs": {"p": text}}),
        json!({"properties": {"a": {"$ref": "#/$defs/list"}}, "$defs": {"p": text, "list": own}}),
        json!({"properties": {"a": {"$ref": "#/$defs/list/$defs/again"}}, "$defs": {"p": text, "list": {
            "$id": "list",
            "$defs": {"p": point(json!({})), "again": list_of("#/$defs/p")},
        }}}),
        json!({"properties": {"a": no_address}, "$defs": {"p": point(json!({}))}}),
    ];
    for parameters in cases {
        Held { parameters, key: "a", are: POINTS, are_not: NO_POINTS }.check();
    }
}

/// A place that an argument reaches in two ways is one place: the limit on `multipleOf` counts it
/// once.
#[test]
fn a_place_reached_in_two_ways_counts_once() {
    Held {
        parameters: json!({
            "properties": {"a": {
                "type": "object",
                "properties": {
                    "whole": {"$ref": "#/$defs/b"},
                    "part": {"$ref": "#/$defs/b/properties/n"},
                },
                "additionalProperties": false,
            }},
            "$defs": {"b": {
                "type": "object",
                "properties": {"n": {"type": "integer", "multipleOf": 600_000}},
                "additionalProperties": false,
            }},
        }),
        key: "a",
        are: &[r#"{"whole": {"n": 600000}, "part": 1200000}"#],
        are_not: &[r#"{"part": 7}"#, r#"{"whole": {"n": 7}}"#],
    }
    .check();
}

/// `count` arguments that each list the next one, the last the first.
fn ring(count: usize) -> Json {
    let argument =
        |at: usize| (format!("a{at}"), list_of(&format!("#/properties/a{}", (at + 1) % count)));
    let properties: serde_json::Map<_, _> = (0..count).map(argument).collect();
    schema(json!({"type": "object", "properties": properties}))
}

/// Every argument takes along what it refers to, so arguments that refer to each other take the
/// square of their number: up to a limit, past which the tools are refused by name.
#[test]
fn tools_whose_arguments_refer_to_too_much_are_refused() {
    let small = ring(100);
    let written = serde_json::to_string(&small).unwrap().len();
    assert!(grammar_of(&small).expect("a grammar").len() < 110 * written);
    let started = std::time::Instant::now();
    let error = grammar_of(&ring(4000)).unwrap_err().to_string();
    assert!(error.contains("16 MiB together"), "{error}");
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
}

/// The kinds of a union that names itself many times are worked out once for each place, not for
/// every way through it. Before, ten names took 14 s and each more half as long again.
#[test]
fn a_union_of_itself_takes_no_time() {
    let mut kinds = vec![json!({"$ref": "#/$defs/a"}); 40];
    kinds.push(json!({"type": "integer"}));
    let parameters = schema(json!({
        "properties": {"a": {"$ref": "#/$defs/a"}},
        "$defs": {"a": {"anyOf": kinds}},
    }));
    let started = std::time::Instant::now();
    let kinds = ValueTypes::of(Some(&parameters), "a");
    assert!(kinds.allows(&Json::Int(1)) && !kinds.has_string());
    assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
}

/// The engine tells at most 256 kinds of white space apart and panics at one more, which ends a
/// server built for release.
#[test]
fn schemas_with_too_many_options_of_their_own_are_refused_by_name() {
    let toy = toy();
    let own = |at: usize| json!({"whitespace_pattern": format!("[ ]{{0,{}}}", at + 1)});
    let lark = |count: usize, format: &ToolFormat| {
        // As many arguments of one tool, or as many tools.
        let arguments: serde_json::Map<_, _> = (0..count)
            .map(|at| (format!("a{at}"), json!({"type": "array", "x-guidance": own(at)})))
            .collect();
        let one = [schema(json!({"type": "object", "properties": arguments}))];
        let many: Vec<Json> =
            (0..count).map(|at| schema(json!({"type": "object", "x-guidance": own(at)}))).collect();
        let schemas = if format.json_arguments() { &many[..] } else { &one[..] };
        let names: Vec<String> = (0..schemas.len()).map(|at| format!("f{at}")).collect();
        let tools: Vec<_> = (names.iter().zip(schemas))
            .map(|(name, schema)| Callable { name, parameters: Some(schema) })
            .collect();
        CallRule { format, tools: &tools, parallel: false, triggered: false }.lark()
    };
    for format in [format(), json_format()] {
        let error = lark(300, &format).expect_err("the engine would panic");
        assert!(matches!(&error, Error::Schema(m) if m.contains("x-guidance")), "{error:?}");
        toy.grammar(Source::Lark(&lark(100, &format).unwrap()));
    }
}

/// The grammar of DSML calls of one tool `t` whose arguments have the schema `parameters`.
fn dsml_grammar_of(parameters: &Json) -> Result<String, Error> {
    let format = dsml_format();
    let tools = [Callable { name: "t", parameters: Some(parameters) }];
    CallRule { format: &format, tools: &tools, parallel: true, triggered: false }.lark()
}

/// The DSML form follows references as the tagged one does: to a place in the tool's schema, to
/// an anchor, to the tool itself, and to a string, which is written as text and not as JSON.
#[test]
fn a_dsml_argument_follows_its_references() {
    let toy = toy();
    let point = point(json!({"$anchor": "point"}));
    let parameters = schema(json!({
        "type": "object",
        "properties": {
            "from": point,
            "to": {"$ref": "#/properties/from"},
            "path": list_of("#point"),
            "child": {"$ref": "#"},
            "unit": {"$ref": "#/components/unit"},
        },
        "additionalProperties": false,
        "components": {"unit": {"type": "string", "enum": ["metre", "mile"]}},
    }));
    let lark = dsml_grammar_of(&parameters).expect("a grammar");
    let sentence = |key: &str, value: &str, is_string: bool| {
        is_sentence(&toy, &lark, &dsml_call("t", &[(key, value, is_string)]))
    };
    for (key, value) in [
        ("to", r#"{"x": 1}"#),
        ("path", r#"[{"x": 1}, {"x": 2}]"#),
        ("child", r#"{"to": {"x": 1}, "unit": "mile"}"#),
    ] {
        assert!(sentence(key, value, false), "{key} {value}\n{lark}");
        assert!(!sentence(key, value, true), "{key} {value} as text\n{lark}");
    }
    for (key, value) in
        [("to", r#"{"y": 1}"#), ("path", r#"["x"]"#), ("child", r#"{"unit": "inch"}"#)]
    {
        assert!(!sentence(key, value, false), "{key} {value}\n{lark}");
    }
    assert!(sentence("unit", "mile", true) && !sentence("unit", "inch", true), "{lark}");
    assert!(!sentence("unit", "\"mile\"", false), "{lark}");

    // A reference that names nothing is refused, also by the number of a copy.
    for reference in ["#/$defs/0", "#/$defs/gone", "#gone"] {
        let parameters = schema(json!({
            "properties": {"a": {"properties": {
                "p": {"$ref": "#/$defs/p"},
                "gone": {"$ref": reference},
            }}},
            "$defs": {"p": point},
        }));
        let lark = dsml_grammar_of(&parameters).expect("a grammar");
        assert!(toy.compiler.compile(Source::Lark(&lark)).is_err(), "{reference}\n{lark}");
    }
}

/// The limits on what the tools of a request may take hold in the DSML form too, over all of its
/// tools.
#[test]
fn dsml_tools_past_the_limits_are_refused_by_name() {
    let error = dsml_grammar_of(&ring(4000)).unwrap_err().to_string();
    assert!(error.contains("16 MiB together"), "{error}");
    let format = dsml_format();
    let lark = |count: usize| {
        let own = |at: usize| json!({"whitespace_pattern": format!("[ ]{{0,{}}}", at + 1)});
        let schemas: Vec<Json> = (0..count)
            .map(|at| {
                schema(json!({"properties": {"a": {"type": "array", "x-guidance": own(at)}}}))
            })
            .collect();
        let names: Vec<String> = (0..count).map(|at| format!("f{at}")).collect();
        let tools: Vec<_> = (names.iter().zip(&schemas))
            .map(|(name, schema)| Callable { name, parameters: Some(schema) })
            .collect();
        CallRule { format: &format, tools: &tools, parallel: false, triggered: false }.lark()
    };
    let error = lark(300).expect_err("the engine would panic");
    assert!(matches!(&error, Error::Schema(m) if m.contains("x-guidance")), "{error:?}");
    toy().grammar(Source::Lark(&lark(100).unwrap()));
}

/// `count` tools whose one argument has the `multipleOf` `first - index`.
fn numbered_tools(count: usize, first: u64) -> Vec<Json> {
    (0..count)
        .map(|index| {
            schema(json!({
                "type": "object",
                "properties": {"a": {"type": "integer", "multipleOf": first - index as u64}},
            }))
        })
        .collect()
}

fn lark_of(format: &ToolFormat, schemas: &[Json]) -> Result<String, Error> {
    let names: Vec<String> = (0..schemas.len()).map(|at| format!("t{at}")).collect();
    let tools: Vec<_> = names
        .iter()
        .zip(schemas)
        .map(|(name, schema)| Callable { name, parameters: Some(schema) })
        .collect();
    CallRule { format, tools: &tools, parallel: true, triggered: false }.lark()
}

/// The bound on `multipleOf` is for one schema; every argument of the tagged and DSML forms and
/// every tool in the JSON form is a schema of its own, so the values over the whole request add
/// up. Equal values count once.
#[test]
fn multiple_of_adds_up_over_the_arguments_and_tools() {
    let toy = toy();
    let two_args = schema(json!({
        "type": "object",
        "properties": {
            "a": {"type": "integer", "multipleOf": 700_001},
            "b": {"type": "integer", "multipleOf": 700_003},
        },
    }));
    for format in [format(), dsml_format()] {
        let error =
            lark_of(&format, std::slice::from_ref(&two_args)).expect_err("arguments add up");
        assert!(
            matches!(&error, Error::Schema(m) if m.contains("arguments") && m.contains("multipleOf")),
            "{error:?}"
        );
    }
    // Two tools in the tagged and DSML forms, and in the JSON form where each tool is one schema.
    for format in [format(), json_format(), dsml_format()] {
        let error = lark_of(&format, &numbered_tools(2, 700_001)).expect_err("tools add up");
        assert!(
            matches!(&error, Error::Schema(m) if m.contains("tools") && m.contains("multipleOf")),
            "{format:?}: {error:?}"
        );
    }
    // The same value in eight tools is one remainder set and compiles.
    let same: Vec<Json> = (0..8)
        .map(|_| {
            schema(json!({"type": "object", "properties": {
                "a": {"type": "integer", "multipleOf": 200_000},
            }}))
        })
        .collect();
    let lark = lark_of(&format(), &same).expect("equal values count once");
    toy.compiler.compile(Source::Lark(&lark)).expect("the grammar compiles");
}

#[test]
fn the_issue_shapes_of_multiple_of_over_tools_are_refused() {
    let one_tool_many = |count: usize| -> Vec<Json> {
        let properties: serde_json::Map<_, _> = (0..count)
            .map(|at| (format!("a{at}"), json!({"type": "integer", "multipleOf": 1_048_576 - at})))
            .collect();
        vec![schema(json!({"type": "object", "properties": properties}))]
    };
    for count in [4, 24] {
        let error = lark_of(&format(), &one_tool_many(count)).expect_err("one tool's arguments");
        assert!(matches!(&error, Error::Schema(m) if m.contains("arguments")), "{error:?}");
    }
    // Eight tools, each with one tool-wide remainder, and sixteen tools with ten remainders each.
    let error = lark_of(&format(), &numbered_tools(8, 1_048_576)).expect_err("eight tools");
    assert!(matches!(&error, Error::Schema(m) if m.contains("tools")), "{error:?}");
    let many: Vec<Json> = (0..16)
        .map(|at| {
            let properties: serde_json::Map<_, _> = (0..10)
                .map(|j| {
                    (format!("m{j}"), json!({"type": "integer", "multipleOf": 104_857 - at - j}))
                })
                .collect();
            schema(json!({"type": "object", "properties": {
                "q": {"type": "object", "properties": properties},
            }}))
        })
        .collect();
    let error = lark_of(&format(), &many).expect_err("sixteen tools");
    assert!(matches!(&error, Error::Schema(m) if m.contains("tools")), "{error:?}");
}
