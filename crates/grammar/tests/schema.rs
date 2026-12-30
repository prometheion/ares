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
    let message = refusal(
        &toy,
        &json!({"type": "object", "properties": {
            "a": {"type": "integer", "multipleOf": 700_001},
            "b": {"type": "integer", "multipleOf": 700_003},
        }}),
    );
    assert!(message.contains("the multipleOf of the JSON schema add up to"), "{message}");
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

/// Refuses a schema in the engine, with a message that names what is too large.
fn refused(toy: &Toy, schema: &Value, what: &str) -> String {
    match toy.compiler.compile(Source::JsonSchema(&schema.to_string())) {
        Err(Error::Compile(message) | Error::Schema(message)) => {
            assert!(message.contains("too large"), "{message}");
            assert!(message.contains(what), "{message}");
            message
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("the schema should not compile"),
    }
}

fn doubling(count: usize, use_schema: impl Fn(&str) -> Value, leaf: Value) -> Value {
    let mut defs = serde_json::Map::new();
    for at in 0..count {
        let definition = if at + 1 == count {
            leaf.clone()
        } else {
            let next = format!("#/$defs/a{}", at + 1);
            json!({
                "type": "object",
                "properties": {"x": use_schema(&next), "y": use_schema(&next)}
            })
        };
        defs.insert(format!("a{at}"), definition);
    }
    json!({"$ref": "#/$defs/a0", "$defs": defs})
}

fn chain(count: usize, leaf: Value) -> Value {
    let mut defs = serde_json::Map::new();
    for at in 0..count {
        let definition = if at + 1 == count {
            leaf.clone()
        } else {
            let next = format!("#/$defs/a{}", at + 1);
            json!({
                "type": "object",
                "properties": {"x": {"$ref": next, "type": "object"}}
            })
        };
        defs.insert(format!("a{at}"), definition);
    }
    json!({"$ref": "#/$defs/a0", "$defs": defs})
}

fn pattern(i: usize) -> Value {
    json!({"type": "string", "pattern": format!("^[ab]*a[ab]{{{i}}}$")})
}

#[test]
fn the_patterns_row_of_the_issue_is_refused() {
    let toy = toy();
    let patterns: Vec<Value> = (0..300)
        .map(|i| json!({"type": "string", "pattern": format!("^[ab]*a[ab]{{{i}}}$")}))
        .collect();
    refused(&toy, &json!({"allOf": patterns}), "patterns");
    let modest: Vec<Value> = (1..=10)
        .map(|i| json!({"type": "string", "pattern": format!("^[a-z]{{{i},}}$")}))
        .collect();
    let modest = json!({"allOf": modest});
    assert!(accepts_json(&toy, &modest, "\"aaaaaaaaaa\""));
    assert!(!accepts_json(&toy, &modest, "\"aaaaaaaaa\""));
}

#[test]
fn patterns_merged_through_any_of_or_a_property_are_refused() {
    let toy = toy();
    let defs: serde_json::Map<_, _> = (1..=24).map(|i| (format!("p{i}"), pattern(i))).collect();
    let through_any = json!({
        "allOf": (1..=24).map(|i| json!({"anyOf": [{"$ref": format!("#/$defs/p{i}")}]})).collect::<Vec<_>>(),
        "$defs": defs,
    });
    refused(&toy, &through_any, "patterns");
    let defs: serde_json::Map<_, _> = (1..=24).map(|i| (format!("p{i}"), pattern(i))).collect();
    let through_property = json!({
        "allOf": (1..=24).map(|i| json!({"type": "object", "properties": {"x": {"$ref": format!("#/$defs/p{i}")}}})).collect::<Vec<_>>(),
        "$defs": defs,
    });
    refused(&toy, &through_property, "patterns");
}

#[test]
fn the_doubling_row_of_the_issue_and_any_of_nullable_not_are_refused() {
    let toy = toy();
    let row = doubling(22, |r| json!({"$ref": r, "type": "object"}), json!({"type": "object"}));
    refused(&toy, &row, "copies");
    let any = doubling(
        22,
        |r| json!({"anyOf": [{"$ref": r}, {"type": "null"}], "type": "object"}),
        json!({"type": "object"}),
    );
    refused(&toy, &any, "copies");
    let nullable =
        doubling(21, |r| json!({"$ref": r, "nullable": true}), json!({"type": "object"}));
    refused(&toy, &nullable, "copies");
    let not =
        doubling(20, |r| json!({"$ref": r, "not": {"type": "null"}}), json!({"type": "object"}));
    refused(&toy, &not, "copies");
    let modest = doubling(8, |r| json!({"$ref": r, "type": "object"}), json!({"type": "object"}));
    assert!(accepts_json(&toy, &modest, "{}"));
    assert!(!accepts_json(&toy, &modest, r#"{"x":1}"#));
}

#[test]
fn the_chain_row_of_the_issue_and_walk_shapes_are_refused() {
    let toy = toy();
    let issued = chain(4000, json!({"type": "object"}));
    refused(&toy, &issued, "copies");
    let modest = chain(100, json!({"type": "object"}));
    assert!(accepts_json(&toy, &modest, "{}"));
    assert!(!accepts_json(&toy, &modest, r#"{"x":1}"#));
    let leaf = json!({"type": "object", "properties": {"z": {"type": "string", "pattern": "^a$"}}});
    let walk = doubling(20, |r| json!({"$ref": r, "type": "object"}), leaf.clone());
    refused(&toy, &walk, "copies");
    let long_walk = chain(4000, leaf);
    refused(&toy, &long_walk, "copies");
}

/// An object whose required names make its Schema weight large without making it slow to use.
fn big_required_object(count: usize) -> Value {
    let required: Vec<Value> = (0..count).map(|i| json!(format!("r{i}"))).collect();
    json!({"type": "object", "required": required})
}

fn narrow_object() -> Value {
    json!({"type": "object", "maxProperties": 0})
}

fn optional_property(inner: Value) -> Value {
    json!({"type": "object", "properties": {"p": inner}})
}

#[test]
fn charge_one_of_options_left_is_bounded() {
    let toy = toy();
    let schema = optional_property(json!({
        "oneOf": (0..500).map(|_| narrow_object()).collect::<Vec<_>>(),
        "allOf": [big_required_object(6000)],
    }));
    refused(&toy, &schema, "copies");
}

#[test]
fn charge_one_of_schema_left_is_bounded() {
    let toy = toy();
    let schema = optional_property(json!({
        "allOf": [big_required_object(6000)],
        "oneOf": (0..500).map(|_| narrow_object()).collect::<Vec<_>>(),
    }));
    refused(&toy, &schema, "copies");
}

#[test]
fn charge_any_of_options_left_is_bounded() {
    let toy = toy();
    let schema = optional_property(json!({
        "anyOf": (0..500).map(|_| narrow_object()).collect::<Vec<_>>(),
        "allOf": [big_required_object(6000)],
    }));
    refused(&toy, &schema, "copies");
}

#[test]
fn charge_any_of_schema_left_is_bounded() {
    let toy = toy();
    let schema = optional_property(json!({
        "allOf": [big_required_object(6000)],
        "anyOf": (0..500).map(|_| narrow_object()).collect::<Vec<_>>(),
    }));
    refused(&toy, &schema, "copies");
}

#[test]
fn charge_object_property_copy_is_bounded() {
    let toy = toy();
    let properties: serde_json::Map<_, _> =
        (0..500).map(|i| (format!("k{i}"), narrow_object())).collect();
    let schema = json!({
        "type": "object",
        "properties": properties,
        "additionalProperties": false,
        "allOf": [{"type": "object", "additionalProperties": big_required_object(6000)}],
    });
    refused(&toy, &schema, "copies");
}

#[test]
fn pattern_properties_are_charged_by_the_cube_of_their_count() {
    let toy = toy();
    let one = |i: usize| (format!("^x{i:03}-"), json!({"type": "string"}));
    let many = |count: usize| -> Value {
        let patterns: serde_json::Map<_, _> = (0..count).map(one).collect();
        json!({"type": "object", "patternProperties": patterns})
    };
    for count in [65, 80, 100, 200] {
        assert!(accepts_json(&toy, &many(count), "{}"), "{count} patterns compile");
    }
    let with_refs = |count: usize| -> Value {
        let properties: serde_json::Map<_, _> = (0..count)
            .map(|i| (format!("o{i}"), json!({"$ref": "#/$defs/o", "type": "object"})))
            .collect();
        let patterns: serde_json::Map<_, _> =
            (0..64).map(|i| (format!("^x{i}-"), json!({"type": "string"}))).collect();
        json!({
            "type": "object",
            "properties": properties,
            "$defs": {"o": {"type": "object", "patternProperties": patterns}},
        })
    };
    let ppall = json!({"allOf": (0..300).map(|i| {
        let mut patterns = serde_json::Map::new();
        patterns.insert(format!("^x{i:03}-"), json!({"type": "string"}));
        json!({"type": "object", "patternProperties": patterns})
    }).collect::<Vec<_>>()});
    for schema in [with_refs(1000), with_refs(3000), ppall] {
        let Err(Error::Compile(message)) =
            toy.compiler.compile(Source::JsonSchema(&schema.to_string()))
        else {
            panic!(
                "{:?} should pass the comparison budget",
                schema.to_string().chars().take(80).collect::<String>()
            )
        };
        assert!(message.contains("too many patternProperties to compare"), "{message}");
    }
}

#[test]
fn an_object_past_the_required_limit_is_refused_before_ordering() {
    let toy = toy();
    let required = |count: usize| -> Value {
        let names: Vec<Value> = (0..count).map(|i| json!(format!("r{i}"))).collect();
        json!({"type": "object", "properties": {}, "required": names})
    };
    let started = std::time::Instant::now();
    let refused = toy.compiler.compile(Source::JsonSchema(&required(21_900).to_string()));
    let Err(Error::Compile(message) | Error::Schema(message)) = refused else {
        panic!("21,900 required members should be refused")
    };
    assert!(message.contains("required members"), "{message}");
    assert!(started.elapsed().as_millis() < 1000, "{:?}", started.elapsed());
    assert!(
        toy.compiler.compile(Source::JsonSchema(&required(21_800).to_string())).is_ok(),
        "21,800 required members compile"
    );
}

#[test]
fn charge_pattern_properties_additional_first_is_bounded() {
    let toy = toy();
    let patterns: serde_json::Map<_, _> =
        (0..64).map(|i| (format!("^a{i:02}"), narrow_object())).collect();
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "patternProperties": patterns,
        "allOf": [{"type": "object", "additionalProperties": big_required_object(40000)}],
    });
    refused(&toy, &schema, "copies");
}

#[test]
fn charge_pattern_properties_additional_second_is_bounded() {
    let toy = toy();
    let patterns: serde_json::Map<_, _> =
        (0..64).map(|i| (format!("^a{i:02}"), narrow_object())).collect();
    let schema = json!({
        "type": "object",
        "additionalProperties": big_required_object(40000),
        "allOf": [{
            "type": "object",
            "additionalProperties": false,
            "patternProperties": patterns,
        }],
    });
    refused(&toy, &schema, "copies");
}

#[test]
fn large_additional_properties_pattern_properties_and_prefix_items_are_refused() {
    let toy = toy();
    let big = {
        let props: serde_json::Map<_, _> =
            (0..1000).map(|i| (format!("p{i}"), json!({"type": "boolean"}))).collect();
        json!({"type": "object", "properties": props})
    };
    let names: serde_json::Map<_, _> = (0..5000).map(|i| (format!("q{i}"), json!({}))).collect();
    let addl = json!({"allOf": [
        {"type": "object", "additionalProperties": big},
        {"type": "object", "properties": names},
    ]});
    refused(&toy, &addl, "copies");
    let names: serde_json::Map<_, _> = (0..5000).map(|i| (format!("q{i}"), json!({}))).collect();
    let patp = json!({
        "type": "object",
        "properties": names,
        "patternProperties": {"^q": big},
    });
    refused(&toy, &patp, "copies");
    let prefix: Vec<Value> = (0..5000).map(|_| json!({})).collect();
    let prefx = json!({"allOf": [
        {"type": "array", "items": big},
        {"type": "array", "prefixItems": prefix},
    ]});
    refused(&toy, &prefx, "copies");
}

#[test]
fn many_required_names_and_a_long_pattern_copied_many_times_are_refused() {
    let toy = toy();
    let required: Vec<Value> = (0..5000).map(|i| json!(format!("name{i}"))).collect();
    let defs = json!({"b": {"type": "object", "required": required}});
    let properties: serde_json::Map<_, _> = (0..8000)
        .map(|i| (format!("q{i}"), json!({"$ref": "#/$defs/b", "type": "object"})))
        .collect();
    let req = json!({"type": "object", "properties": properties, "$defs": defs});
    refused(&toy, &req, "copies");
    let defs = json!({"b": {"type": "string", "pattern": "a".repeat(200_000)}});
    let properties: serde_json::Map<_, _> = (0..8000)
        .map(|i| (format!("q{i}"), json!({"$ref": "#/$defs/b", "type": "object"})))
        .collect();
    let longpat = json!({"type": "object", "properties": properties, "$defs": defs});
    refused(&toy, &longpat, "copies");
}

/// The plain-kind shortcut in the four oneOf/anyOf arms must give the same result as
/// intersecting each option today: compare every pair of representative Schema kinds against
/// `allOf` of the pair, in both key orders for oneOf and anyOf.
#[test]
fn every_pair_of_schema_kinds_intersects_as_all_of() {
    let toy = toy();
    let kinds = vec![
        ("null", json!({"type": "null"})),
        ("any", json!({})),
        ("false", json!(false)),
        ("boolean", json!({"type": "boolean"})),
        ("boolean true", json!({"const": true})),
        ("boolean false", json!({"const": false})),
        ("number", json!({"type": "number"})),
        ("integer", json!({"type": "integer"})),
        ("number const", json!({"const": 1})),
        ("integer const", json!({"const": 2})),
        ("string", json!({"type": "string"})),
        ("string pattern", json!({"type": "string", "pattern": "^a+$"})),
        ("string const", json!({"const": "x"})),
        ("array", json!({"type": "array"})),
        ("array const", json!({"const": [1]})),
        ("object", json!({"type": "object"})),
        ("object const", json!({"const": {"a": 1}})),
    ];
    let candidates = [
        "null",
        "true",
        "false",
        "0",
        "1",
        "2",
        "1.5",
        "\"x\"",
        "\"y\"",
        "\"aa\"",
        "[]",
        "[1]",
        "{}",
        r#"{"a":1}"#,
    ];
    let outcome =
        |schema: &Value| match toy.compiler.compile(Source::JsonSchema(&schema.to_string())) {
            Ok(grammar) => Ok(grammar),
            Err(Error::Compile(message) | Error::Schema(message)) => Err(message),
            Err(other) => panic!("{other:?}"),
        };
    for (name_a, a) in &kinds {
        for (name_b, b) in &kinds {
            let direct_ab = outcome(&json!({"allOf": [a, b]}));
            let direct_ba = outcome(&json!({"allOf": [b, a]}));
            let wrapped = [
                (json!({"oneOf": [a, a], "allOf": [b]}), &direct_ab),
                (json!({"allOf": [b], "oneOf": [a, a]}), &direct_ba),
                (json!({"anyOf": [a, a], "allOf": [b]}), &direct_ab),
                (json!({"allOf": [b], "anyOf": [a, a]}), &direct_ba),
            ];
            for (which, (schema, direct)) in wrapped.iter().enumerate() {
                let got = outcome(schema);
                match (direct, &got) {
                    (Err(want), Err(have)) => {
                        assert_eq!(want, have, "{name_a} x {name_b} arm {which}")
                    }
                    (Ok(want), Ok(have)) => {
                        for text in candidates {
                            let want_ok = accepts(&toy, &mut want.clone(), text);
                            let have_ok = accepts(&toy, &mut have.clone(), text);
                            assert_eq!(
                                want_ok, have_ok,
                                "{name_a} x {name_b} arm {which} on {text}"
                            );
                        }
                    }
                    _ => panic!(
                        "{name_a} x {name_b} arm {which}: allOf={direct:?}, shortcut={got:?}"
                    ),
                }
            }
        }
    }
}

/// `nullable` beside `$ref` became an anyOf over all types, and every option copied the ref
/// target before the two plain kinds were thrown away as incompatible.
#[test]
fn openapi_nullable_refs_compile() {
    let toy = toy();
    let oapi = |k: usize, nullable: bool| -> Value {
        let base = json!({
            "type": "object",
            "properties": (0..30).map(|j| {
                (format!("meta{j}"), json!({"type": "string", "nullable": true}))
            }).collect::<serde_json::Map<_, _>>(),
            "required": ["meta0"],
        });
        let response = |q: usize| {
            let props: serde_json::Map<_, _> = (0..20)
                .map(|j| {
                    let mut property = json!({"$ref": "#/$defs/Sub", "description": "s"});
                    if nullable {
                        property["nullable"] = json!(true);
                    }
                    (format!("r{q}_{j}"), property)
                })
                .collect();
            json!({"allOf": [
                {"$ref": "#/$defs/Base"},
                {"$ref": "#/$defs/Mixin"},
                {"type": "object", "properties": props},
            ]})
        };
        let mut defs = serde_json::Map::new();
        defs.insert("Base".into(), base);
        defs.insert(
            "Mixin".into(),
            json!({
                "type": "object",
                "properties": (0..10).map(|j| {
                    (format!("m{j}"), json!({"type": "string", "format": "date-time"}))
                }).collect::<serde_json::Map<_, _>>(),
            }),
        );
        defs.insert(
            "Sub".into(),
            json!({
                "type": "object",
                "properties": (0..25).map(|j| {
                    (format!("s{j}"), json!({"type": ["string", "null"]}))
                }).collect::<serde_json::Map<_, _>>(),
            }),
        );
        for q in 0..k {
            defs.insert(format!("R{q}"), response(q));
        }
        let mut schema = json!({
            "type": "object",
            "properties": {
                "body": {
                    "oneOf": (0..k).map(|q| json!({"$ref": format!("#/$defs/R{q}")})).collect::<Vec<_>>(),
                    "discriminator": {"propertyName": "kind"},
                },
                "id": {"type": "string", "format": "uuid"},
            },
            "required": ["body"],
        });
        schema["$defs"] = Value::Object(defs);
        schema
    };
    for k in [12, 16, 18, 20, 23] {
        for nullable in [true, false] {
            let schema = oapi(k, nullable);
            assert!(
                toy.compiler.compile(Source::JsonSchema(&schema.to_string())).is_ok(),
                "oapi{k} nullable={nullable}"
            );
        }
    }
}

#[test]
fn a_pattern_merge_past_the_derivative_branch_limit_is_refused_and_leaves_other_grammars_right() {
    let toy = toy();
    let tail =
        |count: usize| -> Value { json!({"allOf": (1..=count).map(pattern).collect::<Vec<_>>()}) };
    for schema in [
        tail(15),
        json!({"allOf": (1..=24).map(|i| {
            json!({"type": "string", "pattern": format!("a.{{{i}}}$")})
        }).collect::<Vec<_>>()}),
        json!({"allOf": (1..=7).map(|i| {
            let branches: Vec<String> = (0..14)
                .map(|j| format!("[a-{}].{{{}}}", (b'a' + j + 1) as char, i + j))
                .collect();
            json!({"type": "string", "pattern": format!("(?:{})$", branches.join("|"))})
        }).collect::<Vec<_>>()}),
        json!({"type": "object", "properties": {"z": tail(15)}}),
    ] {
        let refused = toy.compiler.compile(Source::JsonSchema(&schema.to_string()));
        let Err(Error::Compile(message)) = refused else {
            panic!("{:.80} should be refused", schema.to_string())
        };
        assert!(message.contains("too many branches"), "{message}");
    }
    let lark = format!(
        "T: {}\nstart: T\n",
        (1..=15).map(|i| format!("/^[ab]*a[ab]{{{i}}}$/")).collect::<Vec<_>>().join(" & ")
    );
    let refused = toy.compiler.compile(Source::Lark(&lark));
    let Err(Error::Compile(message)) = refused else {
        panic!("the lexer's relevance check should refuse the merged token")
    };
    assert!(message.contains("relevance") || message.contains("too many branches"), "{message}");
    // No public path reaches the derivre cache that saw this refusal (llguidance builds and
    // drops it while checking the schema), so this compiles with fresh caches and checks only
    // process-level state; `sym_deriv.clear()` is tested inside vendor/derivre.
    let ok = json!({"type": "object", "properties": {
        "x": {"type": "string", "pattern": "^[a-z]+$"},
    }, "required": ["x"]});
    assert!(accepts_json(&toy, &ok, r#"{"x":"abc"}"#));
    assert!(!accepts_json(&toy, &ok, r#"{"x":"a1"}"#));
}

#[test]
fn two_long_patterns_compile() {
    let toy = toy();
    let long =
        format!("^({})$", (0..400).map(|i| format!("region-{i:03}")).collect::<Vec<_>>().join("|"));
    let schema = json!({"allOf": [
        {"type": "string", "pattern": long},
        {"type": "string", "pattern": "^[a-z0-9-]+$"},
    ]});
    assert!(accepts_json(&toy, &schema, "\"region-001\""));
    assert!(!accepts_json(&toy, &schema, "\"region_001\""));
}

#[test]
fn the_harmless_schemas_compile() {
    let toy = toy();
    let nullable_objects = json!({"allOf": (0..16).map(|k| {
        let props: serde_json::Map<_, _> = (0..5).map(|j| (format!("m{k}_{j}"), json!({"type": "string"}))).collect();
        json!({"anyOf": [{"type": "object", "properties": props}, {"type": "null"}]})
    }).collect::<Vec<_>>()});
    assert!(accepts_json(&toy, &nullable_objects, "null"));
    let pattern_properties = json!({"allOf": (0..25).map(|k| {
        json!({
            "type": "object",
            "properties": {},
            "patternProperties": {format!("^x{k}-"): {"type": "string", "pattern": "^[a-z]+$"}}
        })
    }).collect::<Vec<_>>()});
    assert!(accepts_json(&toy, &pattern_properties, "{}"));
    let simple = json!({"allOf": ("abcdefghijklmnopqrstuvwxy".chars().map(|c| {
        json!({"type": "string", "pattern": format!("^[^{c}]*$")})
    }).collect::<Vec<_>>())});
    assert!(accepts_json(&toy, &simple, "\"123\""));
    assert!(!accepts_json(&toy, &simple, "\"a\""));
}

/// A derivre regex whose transition relevance check passes the branch limit enters its error
/// state and stays there instead of reading the shortened alphabet again.
#[test]
fn a_regex_that_errors_on_a_transition_stays_in_its_error_state() {
    use llguidance::derivre::{RegexAst, RegexBuilder, StateID};
    let mut builder = RegexBuilder::new();
    let ast = RegexAst::And(
        (1..=15)
            .map(|i| {
                RegexAst::Repeat(Box::new(RegexAst::Regex(format!("[ab]*a[ab]{{{i}}}"))), 0, 1)
            })
            .collect(),
    );
    let expr = builder.mk(&ast).expect("an expression");
    let mut rx = builder.to_regex_limited(expr, 1_000_000).expect("a regex");
    let initial = rx.initial_state();
    assert_eq!(rx.transition(initial, b'a'), StateID::DEAD);
    assert!(rx.alpha().has_error(), "the branch limit marks the regex");
    assert_eq!(rx.transition(initial, b'b'), StateID::DEAD);
    assert_eq!(rx.transition(initial, b'a'), StateID::DEAD);
}

/// Array merges that pad a missing `items` with `Any` charge every padded item.
#[test]
fn charge_array_prefix_padding_any_is_bounded() {
    let toy = toy();
    let base = optional_property(json!({
        "oneOf": (0..500).map(|_| narrow_object()).collect::<Vec<_>>(),
        "allOf": [big_required_object(4550)],
    }));
    let prefix: Vec<Value> = (0..20_000).map(|_| json!({})).collect();
    let pad = json!({"allOf": [
        {"type": "array", "prefixItems": prefix},
        {"type": "array"},
    ]});
    let schema = json!({
        "type": "object",
        "properties": {"base": base, "pad": pad},
    });
    refused(&toy, &schema, "copies");
}

/// The first operand of an `And` derivative can already be past the branch limit; it is refused
/// before it is paired with a second operand whose bytes do not overlap it.
#[test]
fn a_wide_first_operand_of_an_and_derivative_is_refused() {
    use llguidance::derivre::RegexAst;
    use llguidance::derivre::raw::RelevanceCache;
    let mut branches = Vec::new();
    for i in 0..4200u32 {
        let first = 1 + (i % 70);
        let mut second = 71 + (i / 70);
        if second >= u32::from(b'z') {
            second += 1;
        }
        let mut words = vec![0u32; 8];
        words[(first / 32) as usize] |= 1 << (first % 32);
        words[(second / 32) as usize] |= 1 << (second % 32);
        let tail = vec![(i / 100) as u8 + 1, (i % 100) as u8 + 1];
        branches
            .push(RegexAst::Concat(vec![RegexAst::ByteSet(words), RegexAst::ByteLiteral(tail)]));
    }
    let ast = RegexAst::And(vec![RegexAst::Byte(b'z'), RegexAst::Or(branches)]);
    let mut builder = llguidance::derivre::RegexBuilder::new();
    let expr = builder.mk(&ast).expect("an expression");
    let mut exprs = builder.into_exprset();
    let mut cache = RelevanceCache::new();
    let got = cache.is_non_empty_limited(&mut exprs, expr, 1_000_000);
    assert!(got.is_err(), "the wide first operand is refused before pairing: {got:?}");
}

/// A containment check that ends on the branch limit is not remembered as a false answer.
#[test]
fn a_wide_containment_check_is_not_remembered_as_false() {
    use llguidance::derivre::RegexAst;
    use llguidance::derivre::raw::{DerivCache, RelevanceCache};
    let tail =
        RegexAst::And((1..=15).map(|i| RegexAst::Regex(format!("^[ab]*a[ab]{{{i}}}$"))).collect());
    let small = RegexAst::Repeat(Box::new(tail), 2, 2);
    let big = RegexAst::Repeat(Box::new(RegexAst::Regex("a".to_string())), 3, 3);
    let mut builder = llguidance::derivre::RegexBuilder::new();
    let small = builder.mk(&small).expect("a small expression");
    let big = builder.mk(&big).expect("a big expression");
    let mut exprs = builder.into_exprset();
    let mut deriv = DerivCache::new();
    let mut cache = RelevanceCache::new();
    assert!(
        cache
            .is_contained_in_prefixes(&mut exprs, &mut deriv, small, big, 1_000_000, true)
            .is_err()
    );
    assert!(
        cache
            .is_contained_in_prefixes(&mut exprs, &mut deriv, small, big, 1_000_000, true)
            .is_err(),
        "the branch-limit error was not cached as a false answer"
    );
}
