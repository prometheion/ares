mod common;

use ares_grammar::{Error, Source};
use common::*;
use serde_json::{Value, json};

/// Walks the schema many times and returns the texts of the walks that ended,
/// parsed.
fn samples(toy: &Toy, schema: &Value, walks: u64) -> Vec<Value> {
    let mut g = toy.grammar(Source::JsonSchema(&schema.to_string()));
    let mut out = Vec::new();
    for seed in 1..=walks {
        let (tokens, ended) = walk(toy, &mut g, seed, 500);
        if ended {
            let text = toy.text(&tokens);
            match serde_json::from_str(&text) {
                Ok(value) => out.push(value),
                // A number with an exponent past what a double holds is still JSON.
                Err(e) if e.to_string().contains("out of range") => {}
                Err(e) => panic!("{text:?}: {e}"),
            }
        }
    }
    assert!(out.len() as u64 > walks / 4, "only {} of {walks} walks ended", out.len());
    out
}

fn accepts_json(toy: &Toy, schema: &Value, text: &str) -> bool {
    let mut g = toy.grammar(Source::JsonSchema(&schema.to_string()));
    accepts(toy, &mut g, text)
}

#[test]
fn an_object_schema_gives_objects_with_the_required_members() {
    let toy = toy();
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 12},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "kind": {"enum": ["cat", "dog"]},
            "tags": {"type": "array", "items": {"type": "boolean"}, "maxItems": 3},
        },
        "required": ["name", "age", "kind"],
        "additionalProperties": false,
    });
    for value in samples(&toy, &schema, 60) {
        let object = value.as_object().expect("an object");
        assert!(object.keys().all(|k| ["name", "age", "kind", "tags"].contains(&k.as_str())));
        assert!(object["name"].as_str().unwrap().chars().count() <= 12, "{value}");
        let age = object["age"].as_i64().expect("an integer");
        assert!((0..=150).contains(&age), "{value}");
        assert!(["cat", "dog"].contains(&object["kind"].as_str().unwrap()), "{value}");
        if let Some(tags) = object.get("tags") {
            assert!(
                tags.as_array().unwrap().len() <= 3
                    && tags.as_array().unwrap().iter().all(Value::is_boolean)
            );
        }
    }
}

#[test]
fn a_schema_refuses_text_that_does_not_fit_it() {
    let toy = toy();
    let schema = json!({
        "type": "object",
        "properties": {"n": {"type": "integer"}, "s": {"type": "string"}},
        "required": ["n"],
        "additionalProperties": false,
    });
    assert!(accepts_json(&toy, &schema, r#"{"n":1}"#));
    assert!(accepts_json(&toy, &schema, r#"{"n": 1, "s": "x"}"#));
    assert!(!accepts_json(&toy, &schema, r#"{"s":"x"}"#), "n is required");
    assert!(!accepts_json(&toy, &schema, r#"{"n":"1"}"#), "n is an integer");
    assert!(!accepts_json(&toy, &schema, r#"{"n":1,"z":2}"#), "no other members");
    assert!(!accepts_json(&toy, &schema, r#"[1]"#));
    assert!(!accepts_json(&toy, &schema, r#"{"n":1.5}"#));
}

#[test]
fn references_alternatives_and_patterns_are_followed() {
    let toy = toy();
    let schema = json!({
        "$defs": {"id": {"type": "string", "pattern": "^[a-f0-9]{4}$"}},
        "type": "object",
        "properties": {
            "id": {"$ref": "#/$defs/id"},
            "v": {"anyOf": [{"type": "integer"}, {"type": "null"}, {"const": "x"}]},
        },
        "required": ["id", "v"],
        "additionalProperties": false,
    });
    for value in samples(&toy, &schema, 60) {
        let id = value["id"].as_str().unwrap();
        assert!(
            id.len() == 4 && id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "{value}"
        );
        let v = &value["v"];
        // An integer past 64 bits reads as a double here.
        assert!(v.as_f64().is_some_and(|f| f.fract() == 0.0) || v.is_null() || v == "x", "{value}");
    }
}

#[test]
fn the_json_object_schema_gives_objects_only() {
    let toy = toy();
    let schema = json!({"type": "object"});
    assert!(accepts_json(&toy, &schema, r#"{}"#));
    assert!(accepts_json(&toy, &schema, r#"{"a":[1,{"b":null}],"c":"d"}"#));
    assert!(!accepts_json(&toy, &schema, r#"[1]"#));
    assert!(!accepts_json(&toy, &schema, r#"1"#));
    for value in samples(&toy, &schema, 40) {
        assert!(value.is_object());
    }
}

#[test]
fn white_space_between_the_parts_is_bounded_like_llama_cpps() {
    let toy = toy();
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false});
    assert!(accepts_json(&toy, &schema, "{\"a\":1}"));
    assert!(accepts_json(&toy, &schema, "{ \"a\": 1 }"));
    assert!(accepts_json(&toy, &schema, "{\n\n\t\t\"a\":\n  1\n}"));
    assert!(!accepts_json(&toy, &schema, "{  \"a\":1}"), "two spaces in a row");
    assert!(!accepts_json(&toy, &schema, "{\n\n\n\"a\":1}"), "three line breaks");
}

#[test]
fn keywords_the_engine_does_not_know_are_left_out_as_llama_cpp_leaves_them() {
    let toy = toy();
    let schema = json!({"type": "string", "x-note": "ignored", "format": "no-such-format"});
    assert!(accepts_json(&toy, &schema, r#""hello""#));
    let schema = json!(true);
    assert!(accepts_json(&toy, &schema, r#"{"any":[1,2]}"#));
}

#[test]
fn a_schema_that_is_wrong_is_refused_with_the_reason() {
    let toy = toy();
    let message = |source: Source<'_>| match toy.compiler.compile(source) {
        Ok(_) => panic!("{source:?} should not compile"),
        Err(e) => e,
    };
    assert!(
        matches!(message(Source::JsonSchema("{")), Error::Schema(m) if m.contains("not valid JSON"))
    );
    assert!(
        matches!(message(Source::JsonSchema("[1]")), Error::Schema(m) if m.contains("an object or a boolean"))
    );
    let remote =
        json!({"type": "object", "properties": {"a": {"$ref": "http://example.invalid/x.json"}}});
    let e = message(Source::JsonSchema(&remote.to_string()));
    assert!(matches!(&e, Error::Compile(m) if m.contains("JSON schema")), "{e:?}");
    let bad_type = json!({"type": "nonsense"});
    let e = message(Source::JsonSchema(&bad_type.to_string()));
    assert!(matches!(&e, Error::Compile(_)), "{e:?}");
    let unsatisfiable = json!({"type": "integer", "minimum": 5, "maximum": 1});
    let e = message(Source::JsonSchema(&unsatisfiable.to_string()));
    assert!(matches!(&e, Error::Compile(_)), "{e:?}");
}

/// Why the schema is refused, as this crate says it (`Error::Schema`); the
/// engine's own failures are `Error::Compile`.
fn refusal(toy: &Toy, schema: &Value) -> String {
    match toy.compiler.compile(Source::JsonSchema(&schema.to_string())) {
        Err(Error::Schema(message)) => message,
        Err(other) => panic!("{schema}: the engine refused it, not the crate: {other:?}"),
        Ok(_) => panic!("{schema} should not compile"),
    }
}

/// The engine negates a bound without a check: at the smallest 64-bit integer
/// that is a stack overflow, which ends the server.
#[test]
fn an_integer_the_engine_would_overflow_on_is_refused_by_name() {
    let toy = toy();
    for constant in [i64::MIN, i64::MIN + 1] {
        for schema in [
            json!({"const": constant}),
            json!({"enum": [1, constant]}),
            json!({"const": {"a": [constant]}}),
            json!({"type": "object", "properties": {"const": {"const": constant}}}),
            json!({"$ref": "#/shared/id", "shared": {"id": {"const": constant}}}),
            json!({"$ref": "#/default", "default": {"const": constant}}),
        ] {
            let message = refusal(&toy, &schema);
            assert!(message.contains(&constant.to_string()), "{message}");
        }
    }
    let message = refusal(&toy, &json!({"type": "integer", "enum": [-1e30]}));
    assert!(message.contains("-1e+30") || message.contains("-1e30"), "{message}");
    for (keyword, bound) in [
        ("maximum", json!(i64::MIN)),
        ("maximum", json!(-1e30)),
        ("exclusiveMaximum", json!(i64::MIN + 1)),
    ] {
        for schema in [
            json!({"type": "integer", keyword: bound, "minimum": i64::MIN}),
            json!({"allOf": [{"type": "integer", "minimum": -1e30}, {keyword: bound}]}),
        ] {
            let message = refusal(&toy, &schema);
            assert!(message.contains(keyword), "{message}");
        }
    }
}

/// The engine holds a number as a double, so it would make the model write
/// another integer than the one the schema names.
#[test]
fn a_constant_is_written_exactly_or_refused() {
    let toy = toy();
    for constant in [1_i64 << 53, -(1_i64 << 53), 1_234_567_890_123_456_768, 0, -7] {
        let schema = json!({"enum": [constant]});
        assert!(accepts_json(&toy, &schema, &constant.to_string()), "{constant}");
    }
    for constant in
        [json!((1_i64 << 53) + 1), json!(-1_234_567_890_123_456_789_i64), json!(u64::MAX)]
    {
        let message = refusal(&toy, &json!({"type": "integer", "enum": [1, constant]}));
        assert!(message.contains(&constant.to_string()), "{message}");
    }
    // What is no constant may be any number.
    let schema = json!({"type": "integer", "default": u64::MAX, "examples": [i64::MIN]});
    assert!(accepts_json(&toy, &schema, "5"));
}

/// Generators write the range of an `int64` beside its type.
#[test]
fn the_range_of_a_64_bit_integer_is_a_range() {
    let toy = toy();
    for schema in [
        json!({"type": "integer", "minimum": i64::MIN, "maximum": i64::MAX}),
        json!({"type": "integer", "minimum": i64::MIN}),
        json!({"type": "integer", "exclusiveMinimum": -1e30}),
    ] {
        for text in ["0", "-1", "9000000000000000000", "-9000000000000000000"] {
            assert!(accepts_json(&toy, &schema, text), "{schema}: {text}");
        }
        assert!(!accepts_json(&toy, &schema, "-9223372036854775809"), "{schema}");
        assert!(!accepts_json(&toy, &schema, "1.5"), "{schema}");
    }
}

/// The engine follows every remainder of a `multipleOf`: a large one takes
/// minutes and gigabytes, and a larger one wraps around and is wrong.
#[test]
fn a_multiple_of_more_than_the_engine_can_follow_is_refused_by_name() {
    let toy = toy();
    for schema in [
        json!({"type": "integer", "multipleOf": 16_777_216}),
        json!({"type": "integer", "multipleOf": u32::MAX}),
        json!({"type": "number", "multipleOf": 12_345.678_9}),
        json!({"type": "number", "multipleOf": 3e-9}),
        // Each is within the limit, both together are not.
        json!({"type": "object", "properties": {
            "a": {"type": "integer", "multipleOf": 700_001},
            "b": {"type": "integer", "multipleOf": 700_003},
        }}),
        // One value that must be a multiple of both.
        json!({"allOf": [{"type": "integer", "multipleOf": 9_973}, {"multipleOf": 9_967}]}),
        json!({"$ref": "#/$defs/a", "multipleOf": 9_967,
            "$defs": {"a": {"type": "integer", "multipleOf": 9_973}}}),
    ] {
        let message = refusal(&toy, &schema);
        assert!(message.contains("multipleOf"), "{message}");
    }
}

#[test]
fn a_multiple_the_engine_can_follow_is_held() {
    let toy = toy();
    let cents = json!({"type": "number", "multipleOf": 0.01});
    assert!(accepts_json(&toy, &cents, "12.34") && !accepts_json(&toy, &cents, "12.345"));
    let nanoseconds = json!({"type": "number", "multipleOf": 1e-8});
    assert!(accepts_json(&toy, &nanoseconds, "7.12345678"));
    let pages = json!({"type": "integer", "multipleOf": 4096, "minimum": 0});
    assert!(accepts_json(&toy, &pages, "12288") && !accepts_json(&toy, &pages, "12289"));
    let both = json!({"allOf": [{"type": "integer", "multipleOf": 6}, {"multipleOf": 10}]});
    assert!(accepts_json(&toy, &both, "-30") && !accepts_json(&toy, &both, "20"));
    // Properties do not meet: their common multiple does not count.
    let apart = json!({"type": "object", "properties": {
        "a": {"type": "integer", "multipleOf": 9_973},
        "b": {"type": "integer", "multipleOf": 9_967},
    }});
    assert!(accepts_json(&toy, &apart, r#"{"a":9973,"b":9967}"#));
}

/// `count` definitions that each hold what `item` makes of the name of the next one, the last of
/// the name of the first.
fn circle(count: usize, item: impl Fn(String) -> Value) -> Value {
    let definitions: serde_json::Map<_, _> = (0..count)
        .map(|at| (format!("a{at}!!!"), item(format!("a{}", (at + 1) % count))))
        .collect();
    json!({"$ref": "#/$defs/a0!!!", "$defs": definitions})
}

/// A list of what `reference` names.
fn list_of(reference: String) -> Value {
    json!({"type": "array", "items": {"$ref": reference}})
}

/// The engine calls itself for every schema that a schema refers to, and once more for every
/// other spelling of a reference. Until 2026-12-26 a circle of 400 definitions, 20 KB of a
/// request, was more than its stack held, which ended the server.
#[test]
fn a_schema_deep_over_its_references_is_followed_or_refused() {
    let toy = toy();
    for count in [2000, 12_000] {
        let schema = circle(count, |next| list_of(format!("#/$defs/{next}!!!")));
        assert!(accepts_json(&toy, &schema, "[[[]]]"), "{count}");
        assert!(!accepts_json(&toy, &schema, "[[1]]"), "{count}");
    }
    let spellings = ["!!!", "%21!!", "!%21!", "!!%21", "%21%21!", "%21!%21", "!%21%21"];
    let every_spelling = |next: String| {
        let named = spellings.map(|end| json!({"$ref": format!("#/$defs/{next}{end}")}));
        json!({"anyOf": named})
    };
    for schema in [
        circle(20_000, |next| list_of(format!("#/$defs/{next}!!!"))),
        circle(20_000, |next| list_of(format!("json-schema:///#/$defs/{next}!!!"))),
        circle(20_000, |next| list_of(format!("/#/$defs/{next}!!!"))),
        circle(3500, every_spelling),
        // The least that the engine counts for each schema inside another.
        circle(60_000, |next| json!({"const": null, "$ref": format!("#/$defs/{next}!!!")})),
    ] {
        let refused = toy.compiler.compile(Source::JsonSchema(&schema.to_string()));
        let Err(Error::Compile(message)) = refused else {
            panic!("{:.80} is refused", schema.to_string())
        };
        assert!(message.contains("too large"), "{message}");
    }
}

/// The engine numbers the symbols of a grammar with 16 bits and panics when they are too many,
/// which ends a server built for release. In a test it catches that itself, so it is the message
/// that says who refused the grammar. Until 2026-12-27 these were 540 KB of a request.
#[test]
fn a_grammar_of_more_symbols_than_the_engine_can_number_is_refused_by_name() {
    let toy = toy();
    let chain = |count: usize| {
        let definitions: serde_json::Map<_, _> = (0..count)
            .map(|at| {
                let next = format!("#/$defs/a{}", (at + 1) % count);
                let object = json!({"type": "object", "properties": {"a": {"$ref": next}}});
                (format!("a{at}"), object)
            })
            .collect();
        json!({"$ref": "#/$defs/a0", "$defs": definitions}).to_string()
    };
    let rules = |count: usize| {
        let mut text = String::from("root ::= a0\n");
        for at in 0..count {
            text.push_str(&format!("a{at} ::= \"a\" a{} | \"z\"\n", (at + 1) % count));
        }
        text
    };
    let choice = (0..70_000).map(|at| format!("\"q{at}\"")).collect::<Vec<_>>().join(" | ");
    let (many_schemas, many_rules) = (chain(8000), rules(40_000));
    let choices = format!("start: {choice}\n");
    for source in
        [Source::JsonSchema(&many_schemas), Source::Gbnf(&many_rules), Source::Lark(&choices)]
    {
        let refused = toy.compiler.compile(source);
        let Err(Error::Compile(message)) = refused else { panic!("{refused:?}") };
        assert!(message.contains("symbols"), "{message:.300}");
        assert!(!message.contains("panic"), "{message:.300}");
    }
    let mut most = toy.grammar(Source::JsonSchema(&chain(6000)));
    assert!(accepts(&toy, &mut most, r#"{"a":{"a":{}}}"#));
    assert!(!accepts(&toy, &mut most, r#"{"a":1}"#));
    let mut most = toy.grammar(Source::Gbnf(&rules(20_000)));
    assert!(accepts(&toy, &mut most, "aaaz") && !accepts(&toy, &mut most, "aaa"));
}
