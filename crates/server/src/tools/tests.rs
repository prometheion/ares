//! The splitter of calls on written-out replies.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::*;
use ares_api::DsmlFormat;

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

fn splitter() -> CallSplitter {
    splitter_of(true)
}

/// The splitter of a request that allows more than one call or not.
fn splitter_of(parallel: bool) -> CallSplitter {
    splitter_in(format(), parallel)
}

/// The same for a model that writes its calls in `format`.
fn splitter_in(format: ToolFormat, parallel: bool) -> CallSplitter {
    let weather: Json = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "where": {"type": "object"},
            "note": {"type": ["string", "null", "number"]},
            "unit": {"enum": ["celsius", "fahrenheit"]},
            "hours": {"type": "integer", "minimum": 1, "maximum": 24},
        },
    }))
    .unwrap();
    let tools: HashMap<String, Json> =
        [("get_weather".to_owned(), weather), ("now".to_owned(), Json::Object(Vec::new()))].into();
    CallSplitter::new(format, tools, parallel, "call_".into())
}

/// The splitters of the completions of one request read one copy of the tools' schemas, which
/// can be most of a request (#401), and each gives its calls ids of its own.
#[test]
fn the_completions_of_a_request_share_the_schemas_of_its_tools() {
    let first = splitter();
    let second = first.with_id("call_other_".into());
    assert!(second.shares_tools_with(&first));
    assert_eq!(second.trigger(), first.trigger());
}

/// What a reply comes to: its content, and each call as its id, its name and
/// its arguments.
#[derive(Debug, Default, PartialEq, Eq)]
struct Sorted {
    content: String,
    calls: Vec<(String, String, String)>,
}

impl Sorted {
    fn take(&mut self, parts: Vec<Part>) {
        for part in parts {
            match part {
                Part::Content(text) => {
                    assert!(!text.is_empty(), "an empty part");
                    self.content.push_str(&text);
                }
                Part::Call { index, id, name } => {
                    assert_eq!(index, self.calls.len(), "calls begin in order");
                    self.calls.push((id, name, String::new()));
                }
                Part::Arguments { index, json } => {
                    assert_eq!(index + 1, self.calls.len(), "arguments of the call that is open");
                    assert!(!json.is_empty(), "an empty fragment");
                    self.calls[index].2.push_str(&json);
                }
            }
        }
    }
}

/// The reply sorted when it arrives in the pieces `cuts` make of it.
fn sorted_in(text: &str, cuts: &[usize]) -> Sorted {
    let mut splitter = splitter();
    let mut sorted = Sorted::default();
    let mut from = 0;
    for &cut in cuts.iter().chain([&text.len()]) {
        sorted.take(splitter.push(&text[from..cut]));
        from = cut;
    }
    sorted.take(splitter.finish());
    sorted
}

fn sorted(text: &str) -> Sorted {
    sorted_in(text, &[])
}

fn call(name: &str, arguments: &str) -> (String, String, String) {
    (String::new(), name.to_owned(), arguments.to_owned())
}

fn calls(sorted: &Sorted) -> Vec<(String, String, String)> {
    sorted.calls.iter().map(|(_, name, arguments)| call(name, arguments)).collect()
}

const TWO: &str = "I will look.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nKöln \"am\" Rhein\n\\o/\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=where>\n{\"lat\": 50.9,\n \"lon\": 6.9}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call>";

#[test]
fn a_reply_with_calls_is_content_and_calls_with_json_arguments() {
    let got = sorted(TWO);
    assert_eq!(got.content, "I will look.");
    assert_eq!(
        calls(&got),
        [
            call(
                "get_weather",
                "{\"city\":\"Köln \\\"am\\\" Rhein\\n\\\\o/\",\"days\":3,\"where\":{\"lat\": 50.9,\n \"lon\": 6.9}}"
            ),
            call("now", "{}"),
        ]
    );
    // The arguments are JSON objects with the values the model wrote.
    let first: Value = serde_json::from_str(&got.calls[0].2).unwrap();
    assert_eq!(
        first,
        json!({"city": "Köln \"am\" Rhein\n\\o/", "days": 3, "where": {"lat": 50.9, "lon": 6.9}})
    );
    assert_eq!(got.calls[0].0, "call_0");
    assert_eq!(got.calls[1].0, "call_1");
}

#[test]
fn the_pieces_of_a_stream_give_the_same_however_the_text_is_cut() {
    let whole = sorted(TWO);
    let boundaries: Vec<usize> = (1..TWO.len()).filter(|at| TWO.is_char_boundary(*at)).collect();
    // Two pieces, cut at every position: every marker is split everywhere.
    for &cut in &boundaries {
        assert_eq!(sorted_in(TWO, &[cut]), whole, "cut at {cut}");
    }
    // One character at a time, and in pieces of three and of seven.
    assert_eq!(sorted_in(TWO, &boundaries), whole);
    for step in [3, 7] {
        let cuts: Vec<usize> = boundaries.iter().copied().step_by(step).collect();
        assert_eq!(sorted_in(TWO, &cuts), whole, "pieces of {step}");
    }
}

#[test]
fn no_markup_reaches_the_content_of_a_stream() {
    let boundaries: Vec<usize> = (1..TWO.len()).filter(|at| TWO.is_char_boundary(*at)).collect();
    let mut splitter = splitter();
    let mut from = 0;
    for &cut in boundaries.iter().chain([&TWO.len()]) {
        for part in splitter.push(&TWO[from..cut]) {
            if let Part::Content(text) = part {
                assert!(!text.contains('<') && !text.contains('\n'), "{text:?}");
            }
        }
        from = cut;
    }
}

#[test]
fn text_without_a_call_is_content_as_it_is() {
    for text in ["Sunny.\n", "a < b and <tool> is no tag\n\n", "", "  \n", "ends in <tool_cal"] {
        let got = sorted(text);
        assert_eq!((got.content.as_str(), got.calls.len()), (text, 0));
        let cuts: Vec<usize> = (1..text.len()).collect();
        assert_eq!(sorted_in(text, &cuts), got, "{text:?}");
    }
}

#[test]
fn a_value_is_a_string_or_json_as_the_schema_of_its_argument_says() {
    let one = |key: &str, value: &str| {
        let text = format!(
            "<tool_call>\n<function=get_weather>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>"
        );
        let got = sorted(&text);
        assert_eq!(got.content, "");
        serde_json::from_str::<Value>(&got.calls[0].2).unwrap()[key].clone()
    };
    // A string argument is a string whatever it looks like.
    assert_eq!(one("city", "12"), json!("12"));
    assert_eq!(one("city", ""), json!(""));
    assert_eq!(one("city", "{\"a\": 1}"), json!("{\"a\": 1}"));
    // An argument that is no string is the JSON the model wrote.
    assert_eq!(one("days", "12"), json!(12));
    // One that may be either: JSON of a kind the schema allows, else a string.
    assert_eq!(one("note", "12"), json!(12));
    assert_eq!(one("note", "null"), json!(null));
    assert_eq!(one("note", "true"), json!("true"));
    assert_eq!(one("note", "twelve"), json!("twelve"));
    assert_eq!(one("note", "\"quoted\""), json!("\"quoted\""));
    // An argument the schema does not describe is told the same way.
    assert_eq!(one("extra", "[1, 2]"), json!([1, 2]));
    assert_eq!(one("extra", "some text"), json!("some text"));
}

#[test]
fn a_call_the_end_cuts_stays_as_far_as_it_came() {
    let cut_at = |marker: &str| {
        let at = TWO.find(marker).unwrap() + marker.len();
        sorted(&TWO[..at])
    };
    // Inside the opening or the name: no call.
    for marker in ["<tool_call>", "<tool_call>\n<func", "<function=get_wea"] {
        let got = cut_at(marker);
        assert_eq!((got.content.as_str(), got.calls.len()), ("I will look.", 0), "{marker}");
    }
    // After the name: the call, with arguments that do not close.
    assert_eq!(calls(&cut_at("<function=get_weather>\n")), [call("get_weather", "{")]);
    assert_eq!(calls(&cut_at("<parameter=ci")), [call("get_weather", "{")]);
    assert_eq!(calls(&cut_at("<parameter=city>\n")), [call("get_weather", "{\"city\":")]);
    assert_eq!(calls(&cut_at("Köln")), [call("get_weather", "{\"city\":\"Köln")]);
    assert_eq!(
        calls(&cut_at("<parameter=days>\n3\n</para")),
        [call("get_weather", "{\"city\":\"Köln \\\"am\\\" Rhein\\n\\\\o/\",\"days\":3")]
    );
    // Inside the closing tag of the call: the arguments are all there, and
    // the object is not closed.
    let got = cut_at("</function>\n</tool_c");
    assert!(got.calls[0].2.ends_with("\"lon\": 6.9}"), "{:?}", got.calls);
    assert_eq!(got.content, "I will look.");
    // A cut reply gives the same in a stream.
    let text = &TWO[..TWO.find("Rhein").unwrap()];
    let cuts: Vec<usize> = (1..text.len()).filter(|at| text.is_char_boundary(*at)).collect();
    assert_eq!(sorted_in(text, &cuts), sorted(text));
}

#[test]
fn what_is_not_a_call_in_the_format_is_content() {
    // The trigger and then something else.
    let got = sorted("See <tool_call> for the tag.");
    assert_eq!((got.content.as_str(), got.calls.len()), ("See <tool_call> for the tag.", 0));
    // A call that goes on with what is neither an argument nor its end.
    let got = sorted("<tool_call>\n<function=now>\nand then text");
    assert_eq!(calls(&got), [call("now", "{}")]);
    assert_eq!(got.content, "and then text");
    // Text after a call.
    let got = sorted("<tool_call>\n<function=now>\n</function>\n</tool_call>\nDone.\n");
    assert_eq!(calls(&got), [call("now", "{}")]);
    assert_eq!(got.content, "\nDone.");
}

#[test]
fn a_raw_reply_has_its_calls_at_the_first_marker_after_the_reasoning_or_inside_it() {
    // The reasoning of a raw reply is content, tags and all. The calls
    // start where the rule binds: at the first marker.
    let now = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    for (text, content) in [
        (
            format!("<think>\nI look.\n</think>\n\nSure.\n\n{now}"),
            "<think>\nI look.\n</think>\n\nSure.",
        ),
        (format!("<think>\nI look.\n</think>\n\n{now}"), "<think>\nI look.\n</think>"),
        // The model did not close its thinking: nothing closes it here.
        (format!("<think>\nI look.\n\n{now}\n"), "<think>\nI look."),
        (format!("<think>\n{now}"), "<think>"),
    ] {
        let got = sorted(&text);
        assert_eq!(got.content, content);
        assert_eq!(calls(&got), [call("now", "{}")]);
        let cuts: Vec<usize> = (1..text.len()).collect();
        assert_eq!(sorted_in(&text, &cuts), got);
    }
}

// Calls that drifted from the format (`recover`).

const DRIFTED: &str = "I check.\n\n<function=get_weather>\n<parameter=city>\nKöln\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>";

fn arguments(sorted: &Sorted) -> Vec<(String, Value)> {
    sorted
        .calls
        .iter()
        .map(|(_, name, json)| (name.clone(), serde_json::from_str(json).unwrap()))
        .collect()
}

#[test]
fn a_call_without_its_marker_is_read_back_as_a_call() {
    let want = vec![("get_weather".to_owned(), json!({"city": "Köln", "days": 3}))];
    for text in [
        DRIFTED.to_owned(),
        format!("{DRIFTED}\n</tool_call>"),
        format!("{DRIFTED}\n</tool_call>\n"),
        // The end cut the tags that close the last value and the call.
        DRIFTED.replace("\n</parameter>\n</function>", ""),
        DRIFTED.replace("</function>", ""),
        DRIFTED.replace("\n</parameter>\n</function>", "\n</para"),
        DRIFTED.replace("</function>", "</func"),
    ] {
        let got = sorted(&text);
        assert_eq!(got.content, "I check.", "{text:?}");
        assert_eq!(arguments(&got), want, "{text:?}");
        assert_eq!(got.calls[0].0, "call_0");
        let cuts: Vec<usize> = (1..text.len()).filter(|at| text.is_char_boundary(*at)).collect();
        assert_eq!(sorted_in(&text, &cuts), got, "{text:?} in pieces");
    }
    // A tool without arguments, and text after a call.
    let got = sorted("<function=now>\n</function>\nDone.");
    assert_eq!(arguments(&got), [("now".to_owned(), json!({}))]);
    assert_eq!(got.content, "\nDone.");
}

#[test]
fn the_json_slips_of_a_drifted_call_are_repaired() {
    let one = |key: &str, value: &str| {
        let text = format!(
            "<function=get_weather>\n<parameter={key}>\n{value}\n</parameter>\n</function>"
        );
        let got = sorted(&text);
        (got.content.clone(), arguments(&got).first().map(|(_, a)| a[key].clone()))
    };
    let empty = String::new();
    assert_eq!(
        one("where", "{'lat': 50.9, 'lon': 6.9,}"),
        (empty.clone(), Some(json!({"lat": 50.9, "lon": 6.9})))
    );
    assert_eq!(
        one("where", "{\"open\": True, \"none\": None, \"list\": [1, 2,]"),
        (empty.clone(), Some(json!({"open": true, "none": null, "list": [1, 2]})))
    );
    assert_eq!(one("where", "{'it''s': 1}").1, None, "not JSON after the repairs");
    // A value that may be a string is not repaired: it is the text.
    assert_eq!(one("note", "None"), (empty.clone(), Some(json!("None"))));
    assert_eq!(one("days", "3,").1, None);
    assert!(empty.is_empty());
}

#[test]
fn a_drifted_call_that_is_not_a_call_of_the_tools_stays_text() {
    for text in [
        // A tool nobody offered, an argument it does not have, an argument twice.
        "Use <function=other>\n</function> here.",
        "<function=get_weather>\n<parameter=zip>\n1\n</parameter>\n</function>",
        "<function=get_weather>\n<parameter=days>\n1\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>",
        // A value that is no JSON where JSON must stand.
        "<function=get_weather>\n<parameter=days>\nthree\n</parameter>\n</function>",
        // Text inside the call that is no argument, and an opener with no name.
        "<function=now>\nwell\n</function>",
        "write <function= then a name>",
        "C++ has <functional> and <function=",
    ] {
        let got = sorted(text);
        assert_eq!((got.content.as_str(), got.calls.len()), (text, 0), "{text:?}");
        let cuts: Vec<usize> = (1..text.len()).collect();
        assert_eq!(sorted_in(text, &cuts), got, "{text:?} in pieces");
    }
}

#[test]
fn a_drifted_opener_that_is_followed_by_no_call_goes_out_at_once() {
    // Prose that names the tag of a call: the stream does not wait for the
    // end of the reply to tell it is no call.
    for (text, held) in [
        (
            "I will not call <function=get_weather> because",
            "I will not call <function=get_weather> because",
        ),
        ("<function=get_weather>\nwell, ", "<function=get_weather>\nwell,"),
        ("<function=get_weather>\n<parameter=zip>\n", "<function=get_weather>\n<parameter=zip>"),
        (
            "<function=get_weather>\n<parameter=days>\n3\n</parameter>\nso",
            "<function=get_weather>\n<parameter=days>\n3\n</parameter>\nso",
        ),
    ] {
        let mut splitter = splitter();
        let mut sorted = Sorted::default();
        sorted.take(splitter.push(text));
        assert_eq!(sorted.content, held, "{text:?}: decided before the end");
        sorted.take(splitter.push(" more text"));
        sorted.take(splitter.finish());
        assert_eq!((sorted.content, sorted.calls.len()), (format!("{text} more text"), 0));
    }
    // What may still be a call waits: the start of a tag, or a value not yet closed.
    for text in [
        "<function=get_weather>\n",
        "<function=get_weather>\n<para",
        "<function=get_weather>\n<parameter=days>\n3",
        "<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</func",
    ] {
        let mut splitter = splitter();
        let mut sorted = Sorted::default();
        sorted.take(splitter.push(text));
        assert_eq!(sorted.content, "", "{text:?} waits");
    }
}

#[test]
fn a_reply_that_may_call_once_calls_once_and_the_rest_is_content() {
    let sorted_once = |text: &str| {
        let mut sorted = Sorted::default();
        let mut splitter = splitter_of(false);
        sorted.take(splitter.push(text));
        sorted.take(splitter.finish());
        // The same in pieces.
        let mut pieces = Sorted::default();
        let mut splitter = splitter_of(false);
        for (at, c) in text.char_indices() {
            pieces.take(splitter.push(&text[at..at + c.len_utf8()]));
        }
        pieces.take(splitter.finish());
        assert_eq!(pieces, sorted, "{text:?} in pieces");
        sorted
    };
    let drifted = "<function=now>\n</function>";
    let marked = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    for (first, second) in [(drifted, drifted), (drifted, marked), (marked, drifted)] {
        let text = format!("{first}\n{second}\n");
        let got = sorted_once(&text);
        assert_eq!(calls(&got), [call("now", "{}")], "{text:?}");
        assert_eq!(got.content, format!("\n{second}"), "{text:?}");
    }
    // Allowed more, the same text has two calls.
    let got = sorted(&format!("{drifted}\n{drifted}"));
    assert_eq!(got.calls.len(), 2);
}

/// A small generator of pseudo-random numbers for the property tests.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}

#[test]
fn random_drifted_calls_are_read_back_whole_and_streamed_alike() {
    let mut rng = Lcg(0xd1f7);
    let pieces = ["a", "ö", " ", "\n", "<", ">", "</", "x=y", "\"", "'", "{", "}"];
    for round in 0..300 {
        let mut city = String::new();
        for _ in 0..rng.below(8) {
            city.push_str(pieces[rng.below(pieces.len())]);
        }
        // A value that holds the closing tag would end earlier: not here.
        if city.contains("</parameter>") || city.starts_with('\n') || city.ends_with('\n') {
            continue;
        }
        let days = rng.below(1000) as i64 - 500;
        // Never a whole number, which the text would write as an integer.
        let lat = (rng.below(100) as f64 + 0.5) / 4.0;
        let (where_text, where_value) = match rng.below(3) {
            0 => (format!("{{\"lat\": {lat}}}"), json!({"lat": lat})),
            1 => (format!("{{'lat': {lat},}}"), json!({"lat": lat})),
            _ => (format!("{{\"lat\": {lat}, \"ok\": True"), json!({"lat": lat, "ok": true})),
        };
        let mut arguments = vec![
            ("city", city.clone(), json!(city)),
            ("days", days.to_string(), json!(days)),
            ("where", where_text, where_value),
        ];
        arguments.truncate(1 + rng.below(3));
        let mut text = ["", "Sure.", "Let me look.\n"][rng.below(3)].to_owned();
        text.push_str(["", "\n\n", " "][rng.below(3)]);
        text.push_str("<function=get_weather>\n");
        for (key, raw, _) in &arguments {
            text.push_str(&format!("<parameter={key}>\n{raw}\n</parameter>\n"));
        }
        let ending = ["</function>", "</function>\n</tool_call>", "", "</function>\n</tool_c"];
        text.push_str(ending[rng.below(ending.len())]);
        let want: serde_json::Map<String, Value> =
            arguments.iter().map(|(key, _, value)| ((*key).to_owned(), value.clone())).collect();
        let whole = sorted(&text);
        assert_eq!(
            arguments_of(&whole),
            [("get_weather".to_owned(), Value::Object(want))],
            "round {round}: {text:?}"
        );
        let cuts: Vec<usize> = (0..rng.below(6))
            .map(|_| rng.below(text.len()))
            .filter(|at| *at > 0 && text.is_char_boundary(*at))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(sorted_in(&text, &cuts), whole, "round {round}: {text:?} cut at {cuts:?}");
    }
}

fn arguments_of(sorted: &Sorted) -> Vec<(String, Value)> {
    arguments(sorted)
}

#[test]
fn random_text_that_is_no_call_is_content_byte_for_byte() {
    let mut rng = Lcg(0x7e47);
    let pieces = [
        "<function=",
        "<function=nope>\n",
        "<function=get_weather>\n",
        "<parameter=zip>\n",
        "</parameter>\n",
        "</function>",
        "x",
        " ",
        "\n",
        "<",
        ">",
        "=",
        "ä",
    ];
    for round in 0..500 {
        let mut text = String::new();
        for _ in 0..rng.below(12) {
            text.push_str(pieces[rng.below(pieces.len())]);
        }
        let whole = sorted(&text);
        if !whole.calls.is_empty() {
            continue;
        }
        assert_eq!(whole.content, text, "round {round}");
        let cuts: Vec<usize> = (1..text.len()).filter(|at| text.is_char_boundary(*at)).collect();
        assert_eq!(sorted_in(&text, &cuts), whole, "round {round}: {text:?}");
    }
}

#[test]
fn calls_that_are_not_read_are_counted() {
    let unread = |text: &str| {
        let mut splitter = splitter();
        splitter.push(text);
        splitter.finish();
        splitter.unread()
    };
    assert_eq!(unread(TWO), 0);
    assert_eq!(unread("Plain text."), 0);
    // The marker and then something else, an unknown tool's drifted opener,
    // and a call the end cuts.
    assert_eq!(unread("See <tool_call> for the tag."), 1);
    assert_eq!(unread("<function=nothing>\n<parameter=a>\n1\n</parameter>\n</function>"), 1);
    assert_eq!(unread(&TWO[..TWO.find("Rhein").unwrap()]), 1);
    // Both of the two.
    assert_eq!(unread(&format!("<tool_call>x {TWO}")), 1);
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

/// The reply sorted by a splitter for the JSON form, in the pieces `cuts` make of it.
fn json_sorted_in(text: &str, cuts: &[usize], parallel: bool) -> (Sorted, usize) {
    let mut splitter = splitter_in(json_format(), parallel);
    let mut sorted = Sorted::default();
    let mut from = 0;
    for &cut in cuts.iter().chain([&text.len()]) {
        sorted.take(splitter.push(&text[from..cut]));
        from = cut;
    }
    sorted.take(splitter.finish());
    (sorted, splitter.unread())
}

const HERMES: &str = "I will look.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Köln \\\"am\\\" }]{Rhein}\", \"days\": 3, \"where\": {\"lat\": [50.9, 1]}}}\n</tool_call>\n<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>";

#[test]
fn a_json_object_between_tags_is_a_call_with_the_arguments_as_written() {
    let (got, unread) = json_sorted_in(HERMES, &[], true);
    assert_eq!(got.content, "I will look.");
    assert_eq!(unread, 0);
    assert_eq!(
        calls(&got),
        [
            call(
                "get_weather",
                "{\"city\": \"Köln \\\"am\\\" }]{Rhein}\", \"days\": 3, \"where\": {\"lat\": [50.9, 1]}}"
            ),
            call("now", "{}"),
        ]
    );
    let first: Value = serde_json::from_str(&got.calls[0].2).unwrap();
    assert_eq!(first["city"], "Köln \"am\" }]{Rhein}");
    assert_eq!((got.calls[0].0.as_str(), got.calls[1].0.as_str()), ("call_0", "call_1"));
    // However the text is cut, the same comes out.
    let cuts: Vec<usize> = (1..HERMES.len()).filter(|at| HERMES.is_char_boundary(*at)).collect();
    assert_eq!(json_sorted_in(HERMES, &cuts, true).0, got);
    for step in [2, 3, 7] {
        let cuts: Vec<usize> = cuts.iter().copied().step_by(step).collect();
        assert_eq!(json_sorted_in(HERMES, &cuts, true).0, got, "{step}");
    }
}

#[test]
fn a_json_call_the_end_cuts_stays_as_far_as_it_came_and_is_counted() {
    let at = HERMES.find("\"days\"").unwrap();
    let (got, unread) = json_sorted_in(&HERMES[..at], &[], true);
    assert_eq!(got.content, "I will look.");
    assert_eq!(unread, 1);
    assert!(got.calls[0].2.starts_with("{\"city\": \"Köln"), "{:?}", got.calls);
    // The arguments are complete and the tag is cut: the call is whole.
    let at = HERMES.find("}\n</tool_call>\n<tool_call>").unwrap() + 4;
    let (got, unread) = json_sorted_in(&HERMES[..at], &[], true);
    assert_eq!((got.calls.len(), unread), (1, 0));
    assert!(serde_json::from_str::<Value>(&got.calls[0].2).is_ok());
    // The name is cut: no call.
    let at = HERMES.find("get_wea").unwrap() + 3;
    let (got, unread) = json_sorted_in(&HERMES[..at], &[], true);
    assert_eq!((got.calls.len(), unread), (0, 1));
}

#[test]
fn what_is_not_a_json_call_is_content_and_a_reply_may_call_once() {
    let (got, unread) = json_sorted_in("See <tool_call> for the tag.", &[], true);
    assert_eq!(
        (got.content.as_str(), got.calls.len(), unread),
        ("See <tool_call> for the tag.", 0, 1)
    );
    // Text after a call is content; with one call allowed so are further calls.
    let (got, _) = json_sorted_in(HERMES, &[], false);
    assert_eq!(calls(&got).len(), 1);
    assert!(got.content.contains("<tool_call>"), "{:?}", got.content);
}

#[test]
fn json_arguments_that_are_no_object_make_no_call_and_all_the_text_stays() {
    // No grammar binds these (a lazy one binds everything after the trigger),
    // so only a model that slips outside it writes them.
    for arguments in ["null", "\"{\\\"a\\\": 1}\"", "[1]", "7"] {
        let text = format!(
            "Ok.\n<tool_call>\n{{\"name\": \"now\", \"arguments\": {arguments}}}\n</tool_call>"
        );
        let cuts: Vec<usize> = (1..text.len()).collect();
        for cuts in [&[][..], &cuts] {
            let (got, unread) = json_sorted_in(&text, cuts, true);
            assert!(got.calls.is_empty(), "{arguments}: {:?}", got.calls);
            assert_eq!(got.content, text, "{arguments}");
            assert_eq!(unread, 1, "{arguments}");
        }
    }
    // The name cut before the arguments begin is no call either.
    let (got, unread) =
        json_sorted_in("<tool_call>\n{\"name\": \"now\", \"arguments\": ", &[], true);
    assert_eq!((got.calls.len(), unread), (0, 1));
}

#[test]
fn white_space_before_the_end_of_a_json_call_is_still_its_end() {
    let text =
        "<tool_call>\n{\"name\": \"now\", \"arguments\": {\"a\": 1} \n }\n  </tool_call>\nDone.";
    let cuts: Vec<usize> = (1..text.len()).collect();
    for cuts in [&[][..], &cuts] {
        let (got, unread) = json_sorted_in(text, cuts, true);
        assert_eq!(calls(&got), [call("now", "{\"a\": 1}")]);
        assert_eq!(got.content, "\nDone.");
        assert_eq!(unread, 0);
    }
}

/// What the published templates of Hermes and Qwen2.5 write for the calls of an
/// earlier turn is what the splitter reads back as the same calls: the format
/// comes off the template text, the calls from the template's own rendering.
#[test]
fn calls_written_by_a_published_template_are_read_back() {
    use ares_tokenizer::{ChatOptions, ChatTemplate, Message};
    let call = |name: &str, arguments: &str| ares_api::ToolCall {
        id: Some(format!("call_{name}")),
        name: name.to_owned(),
        arguments: serde_json::from_str(arguments).unwrap(),
    };
    let first = r#"{"city":"Köln \"am\" Rhein","days":3,"where":{"lat":[50.9,1]}}"#;
    for name in [
        "NousResearch-Hermes-3-Llama-3.1-8B-tool_use",
        "NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use",
        "Qwen-Qwen2.5-7B-Instruct",
        "Qwen-QwQ-32B",
        "mistralai-NemoChonk",
    ] {
        let path =
            format!("{}/../tokenizer/tests/templates/{name}.jinja", env!("CARGO_MANIFEST_DIR"));
        let template =
            ChatTemplate::new(&std::fs::read_to_string(path).unwrap(), "<s>", "</s>").unwrap();
        let format = template.tool_format().unwrap_or_else(|| panic!("no format: {name}"));
        let mut assistant = Message::new("assistant", "");
        assistant.tool_calls = vec![call("get_weather", first), call("now", "{}")];
        let options = ChatOptions { add_generation_prompt: false, ..ChatOptions::default() };
        let text =
            template.render(&[Message::new("user", "Hi"), assistant], &[], &options).unwrap();
        // The system prompts of these templates name the tag too: start after the user's turn.
        let user = text.rfind("Hi").unwrap();
        let start = user + text[user..].find(format.trigger()).expect("a call");
        let end = text.rfind(&format.call_close).unwrap() + format.call_close.len();
        // An empty end is found at the very end of the rendering: the last
        // call ends with the bracket of its JSON object.
        let end =
            if format.call_close.is_empty() { text[..end].rfind('}').unwrap() + 1 } else { end };
        let (got, unread) = {
            let mut splitter = splitter_in(format.clone(), true);
            let mut sorted = Sorted::default();
            sorted.take(splitter.push(&text[start..end]));
            sorted.take(splitter.finish());
            (sorted, splitter.unread())
        };
        assert_eq!((got.content.as_str(), unread), ("", 0), "{name}");
        assert_eq!(got.calls.len(), 2, "{name}: {:?}", got.calls);
        assert_eq!(got.calls[0].1, "get_weather", "{name}");
        let read: Value = serde_json::from_str(&got.calls[0].2).unwrap();
        assert_eq!(read, serde_json::from_str::<Value>(first).unwrap(), "{name}");
        assert_eq!((got.calls[1].1.as_str(), got.calls[1].2.as_str()), ("now", "{}"), "{name}");
    }
}

/// Mistral 5 Nano's format: a marker, the name, `[ARGS]` and one JSON object
/// that ends the call.
fn without_end_format() -> ToolFormat {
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

/// The reply sorted by a splitter for the format without an end, in the pieces `cuts` make of it.
fn without_end_sorted_in(text: &str, cuts: &[usize], parallel: bool) -> (Sorted, usize) {
    let mut splitter = splitter_in(without_end_format(), parallel);
    let mut sorted = Sorted::default();
    let mut from = 0;
    for &cut in cuts.iter().chain([&text.len()]) {
        sorted.take(splitter.push(&text[from..cut]));
        from = cut;
    }
    sorted.take(splitter.finish());
    (sorted, splitter.unread())
}

const WITHOUT_END: &str = r#"I will look.[TOOL_CALLS]get_weather[ARGS]{"city": "Köln [ARGS] }]{", "days": 3}[TOOL_CALLS]now[ARGS]{}"#;

#[test]
fn a_call_without_an_end_is_a_call_however_the_text_is_cut() {
    let whole = without_end_sorted_in(WITHOUT_END, &[], true);
    assert_eq!(whole.1, 0);
    assert_eq!(whole.0.content, "I will look.");
    assert_eq!(
        calls(&whole.0),
        [call("get_weather", r#"{"city": "Köln [ARGS] }]{", "days": 3}"#), call("now", "{}"),]
    );
    let cuts = every_cut(WITHOUT_END);
    for &cut in &cuts {
        assert_eq!(without_end_sorted_in(WITHOUT_END, &[cut], true), whole, "cut at {cut}");
    }
    assert_eq!(without_end_sorted_in(WITHOUT_END, &cuts, true), whole);
    for step in [2, 3, 7] {
        let step_cuts: Vec<usize> = cuts.iter().copied().step_by(step).collect();
        assert_eq!(without_end_sorted_in(WITHOUT_END, &step_cuts, true), whole, "{step}");
    }
}

/// What stands behind the last object, white space and all, is the content however the text is
/// cut: there is no end of a call that the white space could belong to.
#[test]
fn text_behind_a_call_without_an_end_is_the_same_however_it_is_cut() {
    let object = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Köln"}"#;
    for (behind, content) in [
        (" Thanks.", " Thanks."),
        ("\n\nThanks.", "\n\nThanks."),
        ("Thanks.", "Thanks."),
        (" \n", ""),
    ] {
        let text = format!("{object}{behind}");
        for parallel in [true, false] {
            let whole = without_end_sorted_in(&text, &[], parallel);
            assert_eq!(whole.0.content, content, "{behind:?}, parallel {parallel}");
            assert_eq!(calls(&whole.0), [call("get_weather", r#"{"city": "Köln"}"#)]);
            let cuts = every_cut(&text);
            for &cut in &cuts {
                assert_eq!(without_end_sorted_in(&text, &[cut], parallel), whole, "at {cut}");
            }
            for step in [1, 2, 3, 7] {
                let some: Vec<usize> = cuts.iter().copied().step_by(step).collect();
                assert_eq!(without_end_sorted_in(&text, &some, parallel), whole, "every {step}");
            }
        }
    }
}

#[test]
fn a_call_without_an_end_is_over_at_its_bracket() {
    let text = r#"I will look.[TOOL_CALLS]get_weather[ARGS]{"city": "Köln", "days": 3}"#;
    let mut splitter = splitter_in(without_end_format(), true);
    let mut sorted = Sorted::default();
    sorted.take(splitter.push(text));
    assert_eq!(sorted.content, "I will look.");
    assert_eq!(calls(&sorted), [call("get_weather", r#"{"city": "Köln", "days": 3}"#)]);
    // The call ended with the bracket; the end of the reply adds nothing.
    assert!(splitter.finish().is_empty(), "the call waits for no more text");
    assert_eq!(splitter.unread(), 0);
}

#[test]
fn a_marker_inside_a_string_of_the_arguments_is_text() {
    let text = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "say [TOOL_CALLS] now", "days": 3}"#;
    let cuts = every_cut(text);
    for cuts in [&[][..], &cuts] {
        let (got, unread) = without_end_sorted_in(text, cuts, true);
        assert_eq!(unread, 0);
        assert_eq!(got.content, "");
        assert_eq!(
            calls(&got),
            [call("get_weather", r#"{"city": "say [TOOL_CALLS] now", "days": 3}"#)]
        );
        let arguments: Value = serde_json::from_str(&got.calls[0].2).unwrap();
        assert_eq!(arguments["city"], "say [TOOL_CALLS] now");
    }
}

/// A call of the JSON form without its marker, bare or in a code fence.
const BARE: &str = "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Köln\", \"days\": 3}}";

fn every_cut(text: &str) -> Vec<usize> {
    (1..text.len()).filter(|at| text.is_char_boundary(*at)).collect()
}

/// Sorted the same however the text is cut; returns it.
fn json_drift(text: &str, parallel: bool) -> (Sorted, usize) {
    let whole = json_sorted_in(text, &[], parallel);
    assert_eq!(json_sorted_in(text, &every_cut(text), parallel), whole, "{text:?} cut everywhere");
    for step in [2, 3, 5, 11] {
        let cuts: Vec<usize> = every_cut(text).into_iter().step_by(step).collect();
        assert_eq!(json_sorted_in(text, &cuts, parallel), whole, "{text:?} every {step}");
    }
    whole
}

#[test]
fn a_json_call_without_its_marker_is_read_back_when_it_ends_the_reply() {
    let args = "{\"city\":\"Köln\",\"days\":3}";
    for text in [
        BARE.to_owned(),
        format!("\n\n{BARE}\n"),
        format!("```json\n{BARE}\n```"),
        format!("\n```\n{BARE}\n```\n"),
        // The spacing the model writes is its own.
        "{ \"name\" :\"get_weather\",\"arguments\":{\"city\": \"Köln\", \"days\": 3}}".to_owned(),
    ] {
        let (got, unread) = json_drift(&text, true);
        assert_eq!(calls(&got), [call("get_weather", args)], "{text:?}");
        assert_eq!(unread, 0, "{text:?}");
        assert_eq!(got.content, "", "{text:?}");
    }
    // Calls in a row, when the request allows several.
    let two = format!("{BARE}\n{{\"name\": \"now\", \"arguments\": {{}}}}");
    let (got, _) = json_drift(&two, true);
    assert_eq!(calls(&got), [call("get_weather", args), call("now", "{}")]);
    // A value inside the schema's bounds is read.
    let inside =
        "{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"celsius\", \"hours\": 24}}";
    let (got, _) = json_drift(inside, true);
    assert_eq!(calls(&got), [call("get_weather", "{\"unit\":\"celsius\",\"hours\":24}")]);
    let (got, unread) = json_drift(&two, false);
    assert_eq!((got.calls.len(), got.content.as_str(), unread), (0, two.as_str(), 1));
}

#[test]
fn a_json_object_that_is_no_call_stays_text() {
    for text in [
        // An example inside an explanation, or after a sentence that may
        // announce one: the reply must begin with the call.
        format!("Let me check.\n\n{BARE}"),
        format!("Here is the format:\n```json\n{BARE}\n```"),
        format!("Let me check.\n```\n{BARE}\n```\n"),
        format!("You call it like this: {BARE} and that is all."),
        format!("Like this:\n```json\n{BARE}\n```\nThat is all."),
        // A fence that is not closed, or text after the object.
        format!("```json\n{BARE}\n"),
        format!("{BARE} and then"),
        // A tool nobody offered, other keys, the keys in another order.
        "{\"name\": \"nothing\", \"arguments\": {}}".to_owned(),
        "{\"name\": \"now\", \"arguments\": {}, \"id\": 1}".to_owned(),
        "{\"arguments\": {}, \"name\": \"now\"}".to_owned(),
        // Arguments that are not the tool's: an unknown key, a wrong kind,
        // not an object, cut by the end.
        "{\"name\": \"get_weather\", \"arguments\": {\"zip\": 1}}".to_owned(),
        "{\"name\": \"get_weather\", \"arguments\": {\"days\": \"three\"}}".to_owned(),
        // Values the schema does not list or bound.
        "{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"kelvin\"}}".to_owned(),
        "{\"name\": \"get_weather\", \"arguments\": {\"hours\": 25}}".to_owned(),
        "{\"name\": \"now\", \"arguments\": null}".to_owned(),
        "{\"name\": \"now\", \"arguments\": \"{}\"}".to_owned(),
        BARE[..BARE.len() - 3].to_owned(),
        // Braces that are code.
        "fn main() { println!(\"{}\", 1); }".to_owned(),
        "{\"name\": \"get_weather\"".to_owned(),
        "{\"na".to_owned(),
        "{".to_owned(),
    ] {
        let (got, _) = json_drift(&text, true);
        assert_eq!((got.calls.len(), got.content.as_str()), (0, text.as_str()), "{text:?}");
    }
    // What was the marker's stays the marker's.
    let (got, unread) = json_drift(HERMES, true);
    assert_eq!((got.calls.len(), unread), (2, 0));
}

/// The brace is held as the possible start of a call without its marker; the
/// marker that shows it was none must still open its own call.
#[test]
fn a_brace_right_before_the_marker_does_not_hide_the_call() {
    for before in ["Open it with {", "{", "{ ", "{\"", "{}", "if (x) {\n"] {
        let text = format!(
            "{before}<tool_call>\n{{\"name\": \"now\", \"arguments\": {{}}}}\n</tool_call>"
        );
        for parallel in [true, false] {
            let (got, unread) = json_drift(&text, parallel);
            assert_eq!(calls(&got), [call("now", "{}")], "{text:?}");
            assert_eq!(got.content, before.trim_end(), "{text:?}");
            assert_eq!(unread, 0, "{text:?}");
        }
    }
}

#[test]
fn a_reply_that_read_a_json_object_as_text_counts_it_unread() {
    let (_, unread) = json_drift(&format!("Example: {BARE} done."), true);
    assert_eq!(unread, 1);
    // Plain braces are not an object that opens a call.
    let (_, unread) = json_drift("a { b } c", true);
    assert_eq!(unread, 0);
}

#[test]
fn the_tagged_form_has_no_json_drift() {
    let mut splitter = splitter();
    let mut sorted = Sorted::default();
    sorted.take(splitter.push(BARE));
    sorted.take(splitter.finish());
    assert_eq!((sorted.calls.len(), sorted.content.as_str()), (0, BARE));
}

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

fn dsml() -> ToolFormat {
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

fn dsml_invoke(name: &str, arguments: &[(&str, &str, bool)]) -> String {
    let mut text = format!("<{DSML} invoke name=\"{name}\">\n");
    for (at, (key, value, is_string)) in arguments.iter().enumerate() {
        if at > 0 {
            text.push('\n');
        }
        text.push_str(&format!(
            "<{DSML} parameter name=\"{key}\" string=\"{}\">{value}</{DSML} parameter>",
            if *is_string { "true" } else { "false" }
        ));
    }
    text.push_str(&format!("\n</{DSML} invoke>"));
    text
}

fn dsml_block(invokes: &[String]) -> String {
    format!("<{DSML} calls>\n{}\n</{DSML} calls>", invokes.join("\n"))
}

fn dsml_sorted_in(text: &str, cuts: &[usize], parallel: bool) -> (Sorted, usize) {
    let mut splitter = splitter_in(dsml(), parallel);
    let mut sorted = Sorted::default();
    let mut from = 0;
    for &cut in cuts.iter().chain([&text.len()]) {
        sorted.take(splitter.push(&text[from..cut]));
        from = cut;
    }
    sorted.take(splitter.finish());
    (sorted, splitter.unread())
}

fn dsml_every_cut(text: &str) -> Vec<usize> {
    (1..text.len()).filter(|at| text.is_char_boundary(*at)).collect()
}

#[test]
fn dsml_text_without_a_call_is_content_as_it_is() {
    for text in [
        "Sunny.\n",
        "a < b and a <\u{ff5c}DSML\u{ff5c} call is no tag\n\n",
        "",
        "  \n",
        "ends in <\u{ff5c}DSML\u{ff5c} call",
    ] {
        let cuts = dsml_every_cut(text);
        for cuts in [&[][..], &cuts] {
            let (got, unread) = dsml_sorted_in(text, cuts, true);
            assert_eq!((got.content.as_str(), got.calls.len(), unread), (text, 0, 0));
        }
    }
}

#[test]
fn dsml_one_call_is_content_and_call_with_json_arguments() {
    let body = dsml_invoke(
        "get_weather",
        &[
            ("city", "Köln \"am\" Rhein\n\\o/", true),
            ("days", "3", false),
            ("where", "{\"lat\": 50.9, \"lon\": 6.9}", false),
            ("note", "null", false),
        ],
    );
    let text = format!("I will look.\n\n{}", dsml_block(&[body]));
    let whole = dsml_sorted_in(&text, &[], true);
    assert_eq!(whole.1, 0);
    assert_eq!(whole.0.content, "I will look.");
    assert_eq!(whole.0.calls.len(), 1);
    assert_eq!(whole.0.calls[0].0, "call_0");
    assert_eq!(whole.0.calls[0].1, "get_weather");
    let got: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
    assert_eq!(
        got,
        json!({
            "city": "Köln \"am\" Rhein\n\\o/",
            "days": 3,
            "where": {"lat": 50.9, "lon": 6.9},
            "note": null
        })
    );
    assert_eq!(dsml_sorted_in(&text, &dsml_every_cut(&text), true), whole);
    let mut splitter = splitter_in(dsml(), true);
    let mut from = 0;
    for &cut in dsml_every_cut(&text).iter().chain([&text.len()]) {
        for part in splitter.push(&text[from..cut]) {
            if let Part::Content(content) = part {
                assert!(!content.contains("DSML") && !content.contains("invoke"), "{content:?}");
            }
        }
        from = cut;
    }
    assert_eq!(dsml_sorted_in(&text, &[], false), whole);
}

#[test]
fn dsml_several_calls_with_json_arrays_and_empty_arguments() {
    let invokes = [
        dsml_invoke(
            "run",
            &[
                ("command", "make \"all\"\n", true),
                ("timeout", "30", false),
                ("flags", "[\"a\", true, null, {\"k\": [1, 2]}]", false),
            ],
        ),
        dsml_invoke("ping", &[]),
    ];
    let text = dsml_block(&invokes);
    let whole = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
    assert_eq!((whole.0.content.as_str(), whole.1), ("", 0));
    assert_eq!(whole.0.calls.len(), 2);
    assert_eq!(whole.0.calls[0].1, "run");
    let first: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
    assert_eq!(
        first,
        json!({
            "command": "make \"all\"\n",
            "timeout": 30,
            "flags": ["a", true, null, {"k": [1, 2]}]
        })
    );
    assert_eq!((whole.0.calls[1].1.as_str(), whole.0.calls[1].2.as_str()), ("ping", "{}"));
    let one = dsml_sorted_in(&text, &[], false);
    assert_eq!(one.0.calls.len(), 1);
    assert!(one.0.content.contains("ping"), "{:?}", one.0.content);
}

#[test]
fn dsml_special_characters_are_escaped_in_strings_and_kept_in_json() {
    let raw =
        "Tab\there, quote \" and \\\\ slash, unicode äöüß 日本 \u{1f600}, <b>tag</b>, </think>";
    let json_value = "{\"s\": \"quote \\\" slash \\\\ 日本 <b>\", \"n\": -2.5e3}";
    let body = dsml_invoke(
        "write",
        &[("text", raw, true), ("config", json_value, false), ("empty", "", true)],
    );
    let text = dsml_block(&[body]);
    let whole = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
    assert_eq!(whole.1, 0);
    let args: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
    assert_eq!(args["text"], json!(raw));
    assert_eq!(
        args["config"],
        serde_json::json!({"s": "quote \" slash \\ 日本 <b>", "n": -2500.0})
    );
    assert_eq!(args["empty"], json!(""));
}

#[test]
fn dsml_malformed_markup_is_content_or_an_unread_call() {
    for text in [
        format!("See <{DSML} calls> for the syntax."),
        format!("<{DSML} calls>\nplain text after the tag"),
    ] {
        let (got, unread) = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
        assert_eq!(got.content, text);
        assert!(got.calls.is_empty());
        assert_eq!(unread, 1);
    }
    let cut = format!("<{DSML} calls>\n<{DSML} invoke name=\"get_we");
    let (got, unread) = dsml_sorted_in(&cut, &[], true);
    assert!(got.calls.is_empty());
    assert_eq!(unread, 1);
    let bad = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"f\">\n<{DSML} parameter name=\"a\" string=\"maybe\">1</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
    );
    let (got, _) = dsml_sorted_in(&bad, &dsml_every_cut(&bad), true);
    assert_eq!(got.calls.len(), 1);
    assert_eq!(got.calls[0].1, "f");
    assert_eq!(got.calls[0].2, "{}");
    assert!(got.content.contains("maybe"), "{:?}", got.content);
    let cut = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"f\">\n<{DSML} parameter name=\"a\" string=\"false\">{{\"x\": [1"
    );
    let (got, unread) = dsml_sorted_in(&cut, &[], true);
    assert_eq!(got.calls.len(), 1);
    assert_eq!(got.calls[0].1, "f");
    assert!(got.calls[0].2.starts_with("{\"a\":"), "{:?}", got.calls);
    assert_eq!(unread, 1);
}

#[test]
fn dsml_a_reply_cut_inside_a_call_never_leaks_markup_to_content() {
    let valid = format!(
        "I will look.\n\n{}",
        dsml_block(&[dsml_invoke("get_weather", &[("city", "Köln", true), ("days", "3", false)])])
    );
    let open = format!("<{DSML} calls>");
    let start = valid.find(&open).unwrap() + open.len();
    for cut in (start..valid.len()).filter(|at| valid.is_char_boundary(*at)) {
        let (got, _) = dsml_sorted_in(&valid[..cut], &[], true);
        assert_eq!(got.content, "I will look.", "cut at {cut}: {:?}", got.calls);
    }
    // A cut inside the closing tag of the block keeps the complete call and
    // drops the partial tag.
    let cut = valid.rfind(&format!("</{DSML} calls>")).unwrap() + 5;
    let (got, _) = dsml_sorted_in(&valid[..cut], &[], true);
    assert_eq!(got.content, "I will look.");
    assert_eq!(got.calls.len(), 1);
}

#[test]
fn dsml_text_before_between_and_behind_calls_is_content() {
    let first = dsml_block(&[dsml_invoke("get_weather", &[("city", "Berlin", true)])]);
    let second = dsml_block(&[dsml_invoke("now", &[])]);
    let text = format!("Before.{first}Between.{second}After.");
    let whole = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
    assert_eq!(whole.1, 0);
    assert_eq!(whole.0.content, "Before.Between.After.");
    let names: Vec<&str> = whole.0.calls.iter().map(|(_, name, _)| name.as_str()).collect();
    assert_eq!(names, ["get_weather", "now"]);
}

#[test]
fn dsml_a_marker_inside_a_string_stays_in_the_string() {
    let raw = format!("a <{DSML} invoke name=\"x\"> b <{DSML} calls> c <{DSML} parameter>");
    let json = format!("{{\"tag\": \"<{DSML} invoke name=\\\"x\\\">\"}}");
    let body = dsml_invoke("write", &[("text", &raw, true), ("config", &json, false)]);
    let text = dsml_block(&[body]);
    let whole = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
    assert_eq!(whole.1, 0);
    let args: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
    assert_eq!(args["text"], json!(raw));
    assert_eq!(args["config"]["tag"], json!(format!("<{DSML} invoke name=\"x\">")));
}

#[test]
fn dsml_a_json_argument_that_is_no_json_is_kept_like_the_other_forms_keep_it() {
    // Neither form repairs or quotes a JSON value the model broke: each
    // passes it through as written, and the arguments are no JSON.
    let raw = "three";
    let want = format!("{{\"days\":{raw}}}");
    assert!(serde_json::from_str::<Value>(&want).is_err());
    let one = vec![call("get_weather", &want)];

    let tagged = format!(
        "<tool_call>\n<function=get_weather>\n<parameter=days>\n{raw}\n</parameter>\n</function>\n</tool_call>"
    );
    let got = sorted(&tagged);
    assert_eq!((got.content.as_str(), calls(&got)), ("", one.clone()));

    let json = format!(
        "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"days\":{raw}}}}}\n</tool_call>"
    );
    let (got, unread) = json_sorted_in(&json, &every_cut(&json), true);
    assert_eq!((got.content.as_str(), calls(&got), unread), ("", one.clone(), 0));

    let without_end = format!("[TOOL_CALLS]get_weather[ARGS]{want}");
    let (got, unread) = without_end_sorted_in(&without_end, &every_cut(&without_end), true);
    assert_eq!((got.content.as_str(), calls(&got), unread), ("", one.clone(), 0));

    let text = dsml_block(&[dsml_invoke("get_weather", &[("days", raw, false)])]);
    let (got, unread) = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
    assert_eq!((got.content.as_str(), calls(&got), unread), ("", one, 0));
}

/// A tagged format whose closing tag has no line break, so a JSON string can
/// hold it.
fn tagged_close() -> ToolFormat {
    let mut format = format();
    format.param_close = "</parameter>".into();
    format
}

#[test]
fn a_tagged_json_value_may_hold_the_closing_tag_inside_a_string() {
    let schema: Json = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "cfg": {"type": ["array", "object"]},
            "n": {"type": "integer"},
        },
        "required": ["cfg", "n"],
    }))
    .unwrap();
    let tools: HashMap<String, Json> = [("f".to_owned(), schema)].into();
    let split = |text: &str, cuts: &[usize]| {
        let mut splitter = CallSplitter::new(tagged_close(), tools.clone(), true, "call_".into());
        let mut sorted = Sorted::default();
        let mut from = 0;
        for &cut in cuts.iter().chain([&text.len()]) {
            sorted.take(splitter.push(&text[from..cut]));
            from = cut;
        }
        sorted.take(splitter.finish());
        (sorted, splitter.unread())
    };
    let values = [
        r#"["x</parameter>y"]"#.to_owned(),
        r#"{"s": "a", "n": 1, "arr": ["x</parameter>y"]}"#.to_owned(),
        r#"{"s": "say \"</parameter>\" now"}"#.to_owned(),
        r#"{"k</parameter>v": 1}"#.to_owned(),
    ];
    for value in values {
        let text = format!(
            "<tool_call>\n<function=f>\n<parameter=cfg>\n{value}</parameter>\
             <parameter=n>\n3</parameter></function>\n</tool_call>"
        );
        let want: Value = serde_json::from_str(&value).unwrap();
        let whole = split(&text, &[]);
        assert_eq!(whole.1, 0, "{value}");
        assert_eq!(whole.0.content, "", "{value}");
        assert_eq!(whole.0.calls.len(), 1, "{value}");
        let args: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
        assert_eq!(args, json!({"cfg": want, "n": 3}), "{value}");
        let every = every_cut(&text);
        assert_eq!(split(&text, &every), whole, "{value} cut everywhere");
        for step in [2, 3, 5] {
            let cuts: Vec<usize> = every.iter().copied().step_by(step).collect();
            assert_eq!(split(&text, &cuts), whole, "{value} every {step}");
        }
    }
}

#[test]
fn a_tagged_json_value_whose_string_is_unfinished_at_the_end_leaves_the_call_open() {
    let schema: Json = serde_json::from_value(json!({
        "type": "object",
        "properties": {"cfg": {"type": ["array", "object"]}},
        "required": ["cfg"],
    }))
    .unwrap();
    let tools: HashMap<String, Json> = [("f".to_owned(), schema)].into();
    let text = "<tool_call>\n<function=f>\n<parameter=cfg>\n{\"s\": \"unfinished";
    let mut splitter = CallSplitter::new(tagged_close(), tools, true, "call_".into());
    let mut sorted = Sorted::default();
    sorted.take(splitter.push(text));
    sorted.take(splitter.finish());
    assert_eq!(sorted.content, "");
    assert_eq!(calls(&sorted), [call("f", "{\"cfg\":{\"s\": \"unfinished")]);
    assert_eq!(splitter.unread(), 1);
}

#[test]
fn a_dsml_json_value_may_hold_the_closing_tag_inside_a_string() {
    let tag = format!("</{DSML} parameter>");
    let values = [
        format!("[\"x{tag}y\"]"),
        format!("{{\"s\": \"a\", \"n\": 1, \"arr\": [\"x{tag}y\"]}}"),
        format!("{{\"s\": \"say \\\"{tag}\\\" now\"}}"),
        format!("{{\"k{tag}v\": 1}}"),
    ];
    for value in values {
        let body = dsml_invoke(
            "f",
            &[("before", "one", true), ("cfg", value.as_str(), false), ("after", "two", true)],
        );
        let text = dsml_block(&[body]);
        let want: Value = serde_json::from_str(&value).unwrap();
        let whole = dsml_sorted_in(&text, &[], true);
        assert_eq!(whole.1, 0, "{value}");
        assert_eq!(whole.0.content, "", "{value}");
        assert_eq!(whole.0.calls.len(), 1, "{value}");
        let args: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
        assert_eq!(args, json!({"before": "one", "cfg": want, "after": "two"}), "{value}");
        assert_eq!(
            dsml_sorted_in(&text, &dsml_every_cut(&text), true),
            whole,
            "{value} cut everywhere"
        );
    }
    // The example the review ran, with a call after it.
    let value = format!("[\"x{tag}y\"]");
    let text =
        format!("I will look.\n\n{}", dsml_block(&[dsml_invoke("f", &[("cfg", &value, false)])]));
    let whole = dsml_sorted_in(&text, &dsml_every_cut(&text), true);
    assert_eq!(whole.1, 0);
    assert_eq!(whole.0.content, "I will look.");
    let args: Value = serde_json::from_str(&whole.0.calls[0].2).unwrap();
    assert_eq!(args["cfg"], json!([format!("x{tag}y")]));
}

#[test]
fn a_dsml_json_value_whose_string_is_unfinished_at_the_end_leaves_the_call_open() {
    let text = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"f\">\n\
         <{DSML} parameter name=\"cfg\" string=\"false\">{{\"s\": \"unfinished"
    );
    let (got, unread) = dsml_sorted_in(&text, &[], true);
    assert_eq!(got.content, "");
    assert_eq!(calls(&got), [call("f", "{\"cfg\":{\"s\": \"unfinished")]);
    assert_eq!(unread, 1);
    // At the end of the reply a closing tag inside the unfinished string is
    // taken as the end of the value.
    let text = format!("{text}</{DSML} parameter>");
    let (got, unread) = dsml_sorted_in(&text, &[], true);
    assert_eq!(got.content, "");
    assert_eq!(calls(&got), [call("f", "{\"cfg\":{\"s\": \"unfinished")]);
    assert_eq!(unread, 1);
}

fn tagged_json_tools() -> HashMap<String, Json> {
    let schema: Json = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "cfg": {"type": ["array", "object"]},
            "ok": {"type": "boolean"},
        },
        "required": ["cfg"],
    }))
    .unwrap();
    [("f".to_owned(), schema.clone()), ("g".to_owned(), schema)].into()
}

fn tagged_json_sorted(
    format: &ToolFormat,
    tools: &HashMap<String, Json>,
    text: &str,
    cuts: &[usize],
) -> (Sorted, usize) {
    let mut splitter = CallSplitter::new(format.clone(), tools.clone(), true, "call_".into());
    let mut sorted = Sorted::default();
    let mut from = 0;
    for &cut in cuts.iter().chain([&text.len()]) {
        sorted.take(splitter.push(&text[from..cut]));
        from = cut;
    }
    sorted.take(splitter.finish());
    (sorted, splitter.unread())
}

fn tagged_one(body: &str) -> String {
    format!("<tool_call>\n<function=f>\n{body}</function>\n</tool_call>")
}

const TAGGED_SECOND_CALL: &str = "<tool_call>\n<function=g>\n<parameter=cfg>\n[1]</parameter>\
                                  <parameter=ok>\ntrue</parameter></function>\n</tool_call>";

fn damaged_json_values() -> Vec<(String, String)> {
    vec![
        ("forgotten bracket".into(), r#"{"a": [1, 2"#.into()),
        ("forgotten quote".into(), r#"{"a": "5"#.into()),
        ("odd quote".into(), r#"5" pipe"#.into()),
        ("odd quote".into(), r#"it"s"#.into()),
        ("raw line break in a string".into(), "{\"a\": \"5\nmore".into()),
    ]
}

#[test]
fn a_tagged_damaged_json_value_ends_at_its_closing_tag() {
    let format = tagged_close();
    let tools = tagged_json_tools();
    let split = |text: &str, cuts: &[usize]| tagged_json_sorted(&format, &tools, text, cuts);
    for (what, value) in damaged_json_values() {
        // Followed by another parameter.
        let text = tagged_one(&format!(
            "<parameter=cfg>\n{value}</parameter><parameter=ok>\ntrue</parameter>"
        ));
        let want = format!("{{\"cfg\":{value},\"ok\":true}}");
        let whole = split(&text, &[]);
        assert_eq!((whole.0.content.as_str(), whole.1), ("", 0), "{what}: {text:?}");
        assert_eq!(calls(&whole.0), [call("f", &want)], "{what}: {text:?}");
        assert_eq!(split(&text, &every_cut(&text)), whole, "{what} at every cut: {text:?}");

        // Followed by the end of the call.
        let text = tagged_one(&format!("<parameter=cfg>\n{value}</parameter>"));
        let want = format!("{{\"cfg\":{value}}}");
        let whole = split(&text, &[]);
        assert_eq!((whole.0.content.as_str(), whole.1), ("", 0), "{what}: {text:?}");
        assert_eq!(calls(&whole.0), [call("f", &want)], "{what}: {text:?}");
        assert_eq!(split(&text, &every_cut(&text)), whole, "{what} at every cut: {text:?}");

        // Followed by a second call.
        let text = format!("{text}\n{TAGGED_SECOND_CALL}");
        let whole = split(&text, &[]);
        assert_eq!(whole.0.calls.len(), 2, "{what}: {text:?}");
        assert_eq!(whole.0.calls[0].1, "f", "{what}: {text:?}");
        assert_eq!(whole.0.calls[0].2, want, "{what}: {text:?}");
        assert_eq!(whole.0.calls[1].1, "g", "{what}: {text:?}");
        assert_eq!(whole.0.calls[1].2, "{\"cfg\":[1],\"ok\":true}", "{what}: {text:?}");
        assert_eq!(whole.1, 0, "{what}: {text:?}");
        assert_eq!(split(&text, &every_cut(&text)), whole, "{what} at every cut: {text:?}");

        // Followed by text.
        let text = format!("{text} Done.");
        let whole = split(&text, &[]);
        assert_eq!(whole.0.calls.len(), 2, "{what}: {text:?}");
        assert_eq!(whole.0.content, " Done.", "{what}: {text:?}");
        assert_eq!(whole.1, 0, "{what}: {text:?}");
        assert_eq!(split(&text, &every_cut(&text)), whole, "{what} at every cut: {text:?}");
    }
}

#[test]
fn a_dsml_damaged_json_value_ends_at_its_closing_tag() {
    for (what, value) in damaged_json_values() {
        // Followed by another parameter.
        let body = dsml_invoke("f", &[("cfg", value.as_str(), false), ("ok", "true", false)]);
        let text = dsml_block(&[body]);
        let want = format!("{{\"cfg\":{value},\"ok\":true}}");
        let whole = dsml_sorted_in(&text, &[], true);
        assert_eq!((whole.0.content.as_str(), whole.1), ("", 0), "{what}: {text:?}");
        assert_eq!(calls(&whole.0), [call("f", &want)], "{what}: {text:?}");
        assert_eq!(
            dsml_sorted_in(&text, &dsml_every_cut(&text), true),
            whole,
            "{what} at every cut: {text:?}"
        );

        // Followed by the end of the call.
        let text = dsml_block(&[dsml_invoke("f", &[("cfg", value.as_str(), false)])]);
        let want = format!("{{\"cfg\":{value}}}");
        let whole = dsml_sorted_in(&text, &[], true);
        assert_eq!((whole.0.content.as_str(), whole.1), ("", 0), "{what}: {text:?}");
        assert_eq!(calls(&whole.0), [call("f", &want)], "{what}: {text:?}");
        assert_eq!(
            dsml_sorted_in(&text, &dsml_every_cut(&text), true),
            whole,
            "{what} at every cut: {text:?}"
        );

        // Followed by a second call.
        let second = dsml_invoke("g", &[("cfg", "[1]", false), ("ok", "true", false)]);
        let text = dsml_block(&[dsml_invoke("f", &[("cfg", value.as_str(), false)]), second]);
        let whole = dsml_sorted_in(&text, &[], true);
        assert_eq!(whole.0.calls.len(), 2, "{what}: {text:?}");
        assert_eq!(whole.0.calls[0].1, "f", "{what}: {text:?}");
        assert_eq!(whole.0.calls[0].2, want, "{what}: {text:?}");
        assert_eq!(whole.0.calls[1].1, "g", "{what}: {text:?}");
        assert_eq!(whole.0.calls[1].2, "{\"cfg\":[1],\"ok\":true}", "{what}: {text:?}");
        assert_eq!(whole.1, 0, "{what}: {text:?}");
        assert_eq!(
            dsml_sorted_in(&text, &dsml_every_cut(&text), true),
            whole,
            "{what} at every cut: {text:?}"
        );

        // Followed by text.
        let text = format!("{text} Done.");
        let whole = dsml_sorted_in(&text, &[], true);
        assert_eq!(whole.0.calls.len(), 2, "{what}: {text:?}");
        assert_eq!(whole.0.content, " Done.", "{what}: {text:?}");
        assert_eq!(whole.1, 0, "{what}: {text:?}");
        assert_eq!(
            dsml_sorted_in(&text, &dsml_every_cut(&text), true),
            whole,
            "{what} at every cut: {text:?}"
        );
    }
}

/// A string that holds the closing tag followed by the end of the call as
/// text falls to the end of the value and of the call: what follows the tag
/// begins as the form goes on, so it is taken for the call's end.
#[test]
fn a_string_holding_the_closing_tag_and_the_call_end_falls_to_the_call_end() {
    let format = tagged_close();
    let close = format.param_close.clone();
    let call_close = format.call_close.clone();
    let value = format!("{{\"s\": \"x{close}{call_close}\"}}");
    let text = format!("<tool_call>\n<function=f>\n<parameter=cfg>\n{value}{close}{call_close}");
    let tools = tagged_json_tools();
    let whole = tagged_json_sorted(&format, &tools, &text, &[]);
    assert_eq!(whole.1, 0);
    assert_eq!(calls(&whole.0), [call("f", "{\"cfg\":{\"s\": \"x}")]);
    assert_eq!(whole.0.content, format!("\"}}{close}{call_close}"));
    assert_eq!(
        tagged_json_sorted(&format, &tools, &text, &every_cut(&text)),
        whole,
        "at every cut"
    );

    let close = format!("</{DSML} parameter>");
    let invoke_close = format!("</{DSML} invoke>");
    let value = format!("{{\"s\": \"x{close}{invoke_close}\"}}");
    let text = dsml_block(&[dsml_invoke("f", &[("cfg", &value, false)])]);
    let (whole, unread) = dsml_sorted_in(&text, &[], true);
    assert_eq!(unread, 0);
    assert_eq!(calls(&whole), [call("f", "{\"cfg\":{\"s\": \"x}")]);
    assert_eq!(whole.content, format!("\"}}{close}\n{invoke_close}\n</{DSML} calls>"));
    assert_eq!(dsml_sorted_in(&text, &dsml_every_cut(&text), true), (whole, unread));
}

#[test]
fn random_damaged_json_calls_stream_whole_and_keep_the_next_call() {
    let mut rng = Lcg(0x5eed_1234);
    let format = tagged_close();
    let tools = tagged_json_tools();
    let pieces = ["a", "1", " ", ",", ":", "\"", "[", "]", "{", "}"];
    let damaged_kinds = ["{\"a\": [1, 2", "{\"a\": \"5", "it\"s", "5\" pipe", "{\"a\": \"5\nmore"];
    for round in 0..5000 {
        let dsml = round % 2 == 0;
        let tag = if dsml { format!("</{DSML} parameter>") } else { format.param_close.clone() };
        let value = match rng.below(6) {
            0 => format!("[\"x{tag}y\"]"),
            1 => format!("{{\"k{tag}v\": 1}}"),
            2 => format!("[\"x{tag}y\"]"),
            3 => {
                let mut value = damaged_kinds[rng.below(damaged_kinds.len())].to_owned();
                for _ in 0..rng.below(3) {
                    value.push_str(pieces[rng.below(pieces.len())]);
                }
                value
            }
            4 => {
                let mut value = damaged_kinds[rng.below(damaged_kinds.len())].to_owned();
                value.push_str(pieces[rng.below(pieces.len())]);
                value
            }
            _ => format!("[{}]", rng.below(100)),
        };
        let with_ok = rng.below(2) == 0;
        let before = ["", "Sure.\n\n", "I look.\n"][rng.below(3)];
        let after = ["", "\nDone.", " Done."][rng.below(3)];
        let want = if with_ok {
            format!("{{\"cfg\":{value},\"ok\":true}}")
        } else {
            format!("{{\"cfg\":{value}}}")
        };
        let (text, whole) = if dsml {
            let first = if with_ok {
                dsml_invoke("f", &[("cfg", value.as_str(), false), ("ok", "true", false)])
            } else {
                dsml_invoke("f", &[("cfg", value.as_str(), false)])
            };
            let second = dsml_invoke("g", &[("cfg", "[1]", false), ("ok", "true", false)]);
            let text = format!("{before}{}{after}", dsml_block(&[first, second]));
            let whole = dsml_sorted_in(&text, &[], true);
            (text, whole)
        } else {
            let first_body = if with_ok {
                format!("<parameter=cfg>\n{value}</parameter><parameter=ok>\ntrue</parameter>")
            } else {
                format!("<parameter=cfg>\n{value}</parameter>")
            };
            let text = format!(
                "{before}{}{after}",
                format_args!("{}{}", tagged_one(&first_body), format!("\n{TAGGED_SECOND_CALL}"))
            );
            let whole = tagged_json_sorted(&format, &tools, &text, &[]);
            (text, whole)
        };
        assert_eq!(whole.0.calls.len(), 2, "round {round}: {text:?}");
        assert_eq!(whole.0.calls[0].1, "f", "round {round}: {text:?}");
        assert_eq!(whole.0.calls[0].2, want, "round {round}: {text:?}");
        assert_eq!(whole.0.calls[1].1, "g", "round {round}: {text:?}");
        assert_eq!(whole.0.calls[1].2, "{\"cfg\":[1],\"ok\":true}", "round {round}: {text:?}");
        assert_eq!(whole.1, 0, "round {round}: {text:?}");
        let mut cuts: Vec<usize> = (0..rng.below(5))
            .map(|_| rng.below(text.len()))
            .filter(|at| *at > 0 && text.is_char_boundary(*at))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        cuts.truncate(3);
        let cut = if dsml {
            dsml_sorted_in(&text, &cuts, true)
        } else {
            tagged_json_sorted(&format, &tools, &text, &cuts)
        };
        assert_eq!(cut, whole, "round {round}: {text:?} cut at {cuts:?}");
    }
}

/// The form of Muse Glimmer's calls.
fn channel_format() -> ToolFormat {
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
    }
}

/// What a call of `name` with the argument `text` 5 comes to, when the request offers `tools`,
/// each with a text that is a string.
fn called(name: &str, tools: &[&str]) -> (String, String, String) {
    let schema: Json =
        serde_json::from_value(json!({"properties": {"text": {"type": "string"}}})).unwrap();
    let tools: HashMap<_, _> =
        tools.iter().map(|name| ((*name).to_owned(), schema.clone())).collect();
    let text = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter \
         name=\"text\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    );
    let sorted = |pieces: &[&str]| {
        let mut splitter = CallSplitter::new(channel_format(), tools.clone(), true, "call_".into());
        let mut sorted = Sorted::default();
        pieces.iter().for_each(|piece| sorted.take(splitter.push(piece)));
        sorted.take(splitter.finish());
        sorted
    };
    let whole = sorted(&[&text]);
    for cut in every_cut(&text) {
        assert_eq!(sorted(&[&text[..cut], &text[cut..]]), whole, "cut at {cut}");
    }
    assert_eq!((whole.content.as_str(), whole.calls.len()), ("", 1));
    calls(&whole).remove(0)
}

/// A namespace the model made up goes: the call is one of the tool before the first dot, or else
/// behind `functions.`, with the arguments of its schema.
#[test]
fn a_made_up_namespace_is_taken_off_the_name_of_a_tool() {
    let made_up = ["bash.bash", "functions.bash", "bash.exec", "bash.", "bash.run.it"];
    for name in ["bash"].into_iter().chain(made_up) {
        assert_eq!(called(name, &["bash", "read"]), call("bash", "{\"text\":\"5\"}"), "{name}");
    }
    let offered = ["web.search", "bash"];
    assert_eq!(called("functions.web.search", &offered), call("web.search", "{\"text\":\"5\"}"));
}

/// A name with a dot the client offers is that tool, also beside a tool of its bare name; and a
/// name the request does not know stays as the model wrote it.
#[test]
fn a_namespace_the_client_offers_stays_and_so_does_an_unknown_name() {
    let offered = ["shell.bash", "bash", "files.read"];
    for name in ["shell.bash", "bash", "files.read"] {
        assert_eq!(called(name, &offered), call(name, "{\"text\":\"5\"}"));
    }
    // Without a schema the value is the JSON it reads as.
    for name in ["read", "files.write", "files.", ".", "", "Bash", "shell.run"] {
        assert_eq!(called(name, &offered), call(name, "{\"text\":5}"), "{name}");
    }
    // A tool that is a namespace too: its unknown member is not the tool.
    let offered = ["web", "web.search"];
    assert_eq!(called("web.fetch", &offered), call("web.fetch", "{\"text\":5}"));
    assert_eq!(called("web.web", &offered), call("web", "{\"text\":\"5\"}"));
}

/// The part behind the dot never takes a call from the tool before it, nor from a namespace the
/// client offers, where the model may mean a member that is missing.
#[test]
fn a_call_does_not_go_to_another_tool_behind_the_dot() {
    for (name, offered) in
        [("bash.exec", &["bash", "exec"][..]), ("bash.ls", &["bash", "ls", "read"])]
    {
        assert_eq!(called(name, offered), call("bash", "{\"text\":\"5\"}"), "{name}");
    }
    for (name, offered) in [
        ("github.delete", &["github.create_issue", "delete"][..]),
        ("web.fetch", &["web", "web.search", "fetch"]),
        ("todo.write", &["write", "todo_write"]),
        ("functions.write", &["write", "functions.read"]),
    ] {
        assert_eq!(called(name, offered), call(name, "{\"text\":5}"), "{name}");
    }
}
