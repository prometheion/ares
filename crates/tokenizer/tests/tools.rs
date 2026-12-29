//! How the real chat templates write the calls of tools.
//!
//! The templates are read from the synthetic byte-level `qwen35` file and the
//! model files named by `ARES_TEST_QWEN38_27B` (Qwen3.8-27B) and
//! `ARES_TEST_FLASH_NEXT` (Qwen3.8-Flash-Next, first part); a test says so and
//! passes when a file is not named. Reading the metadata of a file needs no GPU.

use ares_api::{Tool, ToolCall};
use ares_gguf::Gguf;
use ares_tokenizer::{ChatOptions, ChatTemplate, EncodeOptions, Message, Tokenizer};

mod common;

const SYNTHETIC: &str = "synthetic qwen35";
const FILES: [(&str, &str); 3] = [
    (SYNTHETIC, "synthetic qwen35"),
    ("ARES_TEST_QWEN38_27B", "Qwen3.8-27B"),
    ("ARES_TEST_FLASH_NEXT", "Qwen3.8-Flash-Next"),
];

fn tokenizer_of(variable: &str, what: &str) -> Option<Tokenizer> {
    if variable == SYNTHETIC {
        eprintln!("{what}: the synthetic byte-level qwen35 file");
        return Some(common::synthetic_qwen35());
    }
    match std::env::var_os(variable) {
        Some(path) => Some(Tokenizer::from_gguf(&Gguf::open(path).unwrap()).unwrap()),
        None => {
            eprintln!("skipped: set {variable} to the model file of {what}");
            None
        }
    }
}

/// The form all three templates write a call in.
fn tagged() -> ares_api::ToolFormat {
    ares_api::ToolFormat {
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

fn weather() -> Tool {
    let schema = r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}"#;
    Tool {
        name: "get_weather".into(),
        description: "The weather of a city.".into(),
        parameters: serde_json::from_str(schema).unwrap(),
    }
}

#[test]
fn the_three_templates_write_calls_in_the_tagged_form() {
    for (variable, what) in FILES {
        let Some(tokenizer) = tokenizer_of(variable, what) else { continue };
        assert_eq!(tokenizer.tool_format(), Some(tagged()), "{what}");
    }
}

#[test]
fn the_tags_of_a_call_are_tokens_of_their_own_and_print_as_text() {
    for (variable, what) in FILES {
        let Some(tokenizer) = tokenizer_of(variable, what) else { continue };
        for tag in ["<tool_call>", "</tool_call>"] {
            let tokens =
                tokenizer.encode(tag, EncodeOptions { add_special: false, parse_special: true });
            assert_eq!(tokens.len(), 1, "{what}: {tag} is {tokens:?}");
            // A generated token reaches the reply as its piece without the
            // control tokens: the tag must be among the text.
            assert_eq!(tokenizer.piece(tokens[0], false).unwrap(), tag.as_bytes(), "{what}");
        }
    }
}

#[test]
fn tools_a_call_and_its_result_are_rendered_by_the_three_templates() {
    for (variable, what) in FILES {
        let Some(tokenizer) = tokenizer_of(variable, what) else { continue };
        let mut assistant = Message::new("assistant", "I will look it up.");
        assistant.tool_calls = vec![
            ToolCall {
                id: Some("call_1".into()),
                name: "get_weather".into(),
                arguments: serde_json::from_str(r#"{"city":"Köln","days":3}"#).unwrap(),
            },
            ToolCall {
                id: Some("call_2".into()),
                name: "get_weather".into(),
                arguments: serde_json::from_str(r#"{"city":"Bonn\nBeuel"}"#).unwrap(),
            },
        ];
        let mut first = Message::new("tool", "12 degrees");
        first.tool_call_id = "call_1".into();
        let mut second = Message::new("tool", "13 degrees");
        second.tool_call_id = "call_2".into();
        let messages = [Message::new("user", "How is the weather?"), assistant, first, second];
        let text = tokenizer
            .render_chat(&messages, &[weather()], &ChatOptions::default())
            .unwrap_or_else(|e| panic!("{what}: {e}"));

        // The tools are listed for the model, with the schema of each.
        assert!(
            text.contains(
                "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\""
            ),
            "{what}: {text}"
        );
        assert!(text.contains("</tools>"), "{what}");
        // The calls stand in the assistant's turn as the format says, a
        // string as it is and a number as JSON.
        let calls = "I will look it up.\n\n<tool_call>\n<function=get_weather>\n\
                     <parameter=city>\nKöln\n</parameter>\n<parameter=days>\n3\n</parameter>\n\
                     </function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n\
                     <parameter=city>\nBonn\nBeuel\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
        assert!(text.contains(calls), "{what}: {text}");
        // The results come back in one user turn.
        let results = "<|im_start|>user\n<tool_response>\n12 degrees\n</tool_response>\n\
                       <tool_response>\n13 degrees\n</tool_response><|im_end|>\n";
        assert!(text.contains(results), "{what}: {text}");
        assert!(text.ends_with("<|im_start|>assistant\n<think>\n"), "{what}");
    }
}

/// A chat template as its maker published it, from llama.cpp's collection
/// (`tests/templates/`): the form of its calls is read off the text.
fn published(name: &str) -> ares_tokenizer::ChatTemplate {
    let path = format!("{}/tests/templates/{name}.jinja", env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(&path).unwrap();
    ares_tokenizer::ChatTemplate::new(&source, "<s>", "</s>").unwrap()
}

/// The form of Hermes and Qwen2.5: one JSON object between tags.
fn json_object() -> ares_api::ToolFormat {
    ares_api::ToolFormat {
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

#[test]
fn the_published_hermes_and_qwen25_templates_write_calls_as_a_json_object() {
    // Qwen2.5 writes the answer before the calls; Hermes writes none for a
    // turn that calls tools, so the calls start at the turn.
    let qwen = published("Qwen-Qwen2.5-7B-Instruct").tool_format().expect("Qwen2.5");
    assert_eq!(qwen, json_object());
    assert_eq!(published("Qwen-QwQ-32B").tool_format().expect("QwQ"), json_object());
    for name in [
        "NousResearch-Hermes-3-Llama-3.1-8B-tool_use",
        "NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use",
    ] {
        let format = published(name).tool_format().unwrap_or_else(|| panic!("no format: {name}"));
        assert_eq!(format, json_object(), "{name}");
        assert_eq!(format.trigger(), "<tool_call>");
    }
}

/// Mistral 5 Nano's form: a marker, the name, `[ARGS]` and one JSON object
/// that ends the call, with nothing behind it.
#[test]
fn a_call_that_ends_with_its_object_has_a_format() {
    let format = published("mistralai-NemoChonk").tool_format().expect("Mistral 5 Nano");
    assert_eq!(
        format,
        ares_api::ToolFormat {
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
    );
    assert_eq!(format.trigger(), "[TOOL_CALLS]");
}

/// The forms of the calls of every template of the collection: a line per
/// template with the pieces that open a call, close the name and close the
/// call, or `-` where the template has no form, and a line that says the
/// template is refused where `ChatTemplate::new` refuses it.
#[test]
fn the_collection_has_the_formats_it_had() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut names: Vec<String> = std::fs::read_dir(dir.join("templates"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "jinja"))
        .map(|path| path.file_name().unwrap().to_str().unwrap().to_owned())
        .collect();
    names.sort();
    let mut lines = String::new();
    for name in names {
        let source = std::fs::read_to_string(dir.join("templates").join(&name)).unwrap();
        let line = match ChatTemplate::new(&source, "<s>", "</s>") {
            Err(error) => format!("{name}: refused ({error})"),
            Ok(template) => match template.tool_format() {
                None => format!("{name}: -"),
                Some(format) => format!(
                    "{name}: {} | {} | {}",
                    format.call_open.escape_debug(),
                    format.name_close.escape_debug(),
                    format.call_close.escape_debug(),
                ),
            },
        };
        lines.push_str(&line);
        lines.push('\n');
    }
    let golden = dir.join("golden/tool-formats.txt");
    assert_eq!(std::fs::read_to_string(&golden).unwrap(), lines);
}

/// DeepSeek-V4.1's DSML form: a block of calls whose arguments say in their
/// tag whether the value is text or JSON.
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
    let template = ChatTemplate::new(DSML_TEMPLATE, "", "").expect("the template compiles");
    let format = template.tool_format().expect("a DSML format");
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
    let template = ChatTemplate::new(&other, "", "").expect("the other template compiles");
    let format = template.tool_format().expect("the other DSML format");
    let dsml = format.dsml.expect("the DSML pieces");
    assert_eq!(dsml.calls_open, "<\u{ff5c}DSML\u{ff5c}function_calls>");
    assert_eq!(dsml.calls_close, "</\u{ff5c}DSML\u{ff5c}function_calls>");

    // A template without the type attribute is no form this knows.
    let untyped = DSML_TEMPLATE
        .replace("'\" string=\"' + ('true' if v is string else 'false') + '\">'", "'\">'");
    let template = ChatTemplate::new(&untyped, "", "").expect("the untyped template compiles");
    assert_eq!(template.tool_format(), None);
}
