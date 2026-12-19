//! A call opened inside the thinking, through the real chat templates.
//!
//! A model that opens a call without closing its thinking generates the
//! reasoning, the marker and the call. The server hands the client the
//! reasoning and the call; the client sends both back with the result of the
//! call; the chat template writes the turn into the next prompt. The test
//! here plays that through with the template and the vocabulary of a model
//! file: what the template declares, what the server makes of the tokens,
//! what the next prompt looks like, and how much of the generated sequence it
//! repeats. The engine is not run. The templates are those of the synthetic
//! byte-level `qwen35` file and of the model files named by
//! `ARES_TEST_QWEN38_27B` (Qwen3.8-27B), `ARES_TEST_FLASH_NEXT`
//! (Qwen3.8-Flash-Next, first part) and `ARES_TEST_QWEN4_35B` (Qwen4-35B-A3B,
//! first part); the test says so and passes when a file is not named.

use ares_api::ChatFormat;
use ares_gguf::Gguf;
use ares_tokenizer::{ChatOptions, EncodeOptions, Message, Tokenizer};

use super::*;
use crate::reasoning::Splitter;
use crate::reasoning::templates::streamed;
use crate::sorter::{Piece, Sorter};

const SYNTHETIC: &str = "synthetic qwen35";
const FILES: [(&str, &str); 4] = [
    (SYNTHETIC, "synthetic qwen35"),
    ("ARES_TEST_QWEN38_27B", "Qwen3.8-27B"),
    ("ARES_TEST_FLASH_NEXT", "Qwen3.8-Flash-Next"),
    ("ARES_TEST_QWEN4_35B", "Qwen4-35B-A3B"),
];

const SCHEMA: &str = r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}"#;
const REASONING: &str = "The user asks for the weather in Köln.\nI look it up.";
const ARGUMENTS: &str = r#"{"city":"Köln","days":3}"#;

/// A reply as the server sorts it: the reasoning, the content, and each call
/// as its name and its arguments.
type Sorted = (String, String, Vec<(String, String)>);

struct Rig {
    name: &'static str,
    tokenizer: Tokenizer,
}

impl Rig {
    fn options(&self) -> ChatOptions {
        // The server's default: the thinking of earlier turns stays in the prompt.
        let preserve = ("preserve_reasoning".to_owned(), ares_api::Json::Bool(true));
        ChatOptions { variables: vec![preserve], ..ChatOptions::default() }
    }

    fn render(&self, messages: &[Message]) -> String {
        let weather = ares_api::Tool {
            name: "get_weather".into(),
            description: "The weather of a city.".into(),
            parameters: serde_json::from_str(SCHEMA).unwrap(),
        };
        self.tokenizer
            .render_chat(messages, &[weather], &self.options())
            .unwrap_or_else(|e| panic!("{}: {e}", self.name))
    }

    fn tokens(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, EncodeOptions { add_special: false, parse_special: true })
    }

    /// What the server makes of the tokens a model generated: the sorter of
    /// a request with tools that may be called, fed the text of the tokens
    /// one after the other.
    fn sorted(&self, format: &ChatFormat, generated: &[u32]) -> Sorted {
        let thinking = format.thinking.as_ref().expect("the template thinks");
        let tools = [Tool {
            parameters: serde_json::from_str(SCHEMA).unwrap(),
            ..Tool::new("get_weather")
        }];
        let calls = splitter(format.tools.clone().unwrap(), &tools, true, ares_api::RequestId(1));
        let mut sorter =
            Sorter::new(Splitter::extracting(thinking, &thinking.prompt_on), Some(calls));
        let mut pieces = Vec::new();
        for text in streamed(&self.tokenizer, generated) {
            pieces.extend(sorter.push(&text));
        }
        pieces.extend(sorter.finish());
        let mut sorted = Sorted::default();
        for piece in pieces {
            match piece {
                Piece::Text(split) => {
                    sorted.0.push_str(&split.reasoning);
                    sorted.1.push_str(&split.content);
                }
                Piece::Call { name, .. } => sorted.2.push((name, String::new())),
                Piece::Arguments { index, json } => sorted.2[index].1.push_str(&json),
            }
        }
        sorted
    }
}

fn rigs() -> Vec<Rig> {
    let mut rigs = Vec::new();
    for (variable, name) in FILES {
        let path = if variable == SYNTHETIC {
            synthetic_qwen35_path()
        } else {
            match std::env::var_os(variable) {
                Some(path) => std::path::PathBuf::from(path),
                None => {
                    eprintln!("skipped: set {variable} to the model file of {name}");
                    continue;
                }
            }
        };
        let tokenizer = Tokenizer::from_gguf(&Gguf::open(path).unwrap()).unwrap();
        rigs.push(Rig { name, tokenizer });
    }
    rigs
}

/// The synthetic byte-level `qwen35` file with Qwen3.5's own chat template,
/// written once into the build's test directory.
fn synthetic_qwen35_path() -> std::path::PathBuf {
    use std::sync::OnceLock;
    static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("ares-tools-templates-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("synthetic-qwen35.gguf");
        ares_model::qwen35::synthetic::Synthetic::new(
            ares_model::qwen35::synthetic::Shape::byte_vocab(),
        )
        .write(&path)
        .unwrap();
        path
    })
    .clone()
}

#[test]
fn a_call_opened_inside_the_thinking_goes_back_as_the_template_writes_a_call_after_it() {
    for rig in rigs() {
        let name = rig.name;
        // The marker and the tags are what the template declares.
        let format = ares_model::chat::chat_format(&rig.tokenizer, &rig.options());
        let thinking = format.thinking.clone().expect(name);
        let tools = format.tools.clone().expect(name);
        assert_eq!((tools.trigger(), thinking.end_tag()), ("<tool_call>", "</think>"), "{name}");
        // Qwen3.x writes the tags on lines of their own, Qwen4 without white space.
        assert!(
            [("<think>\n", "\n</think>\n\n"), ("<think>", "</think>")]
                .contains(&(thinking.start.as_str(), thinking.end.as_str())),
            "{name}: {thinking:?}"
        );
        let call = format!(
            "{}get_weather{}{}city{}Köln{}{}days{}3{}{}",
            tools.call_open,
            tools.name_close,
            tools.param_open,
            tools.key_close,
            tools.param_close,
            tools.param_open,
            tools.key_close,
            tools.param_close,
            tools.call_close
        );

        let question = Message::new("user", "How is the weather in Köln?");
        let prompt_text = rig.render(std::slice::from_ref(&question));
        assert!(prompt_text.ends_with(&thinking.prompt_on), "{name}: the prompt opens the block");
        let prompt = rig
            .tokenizer
            .encode(&prompt_text, EncodeOptions { add_special: true, parse_special: true });
        let end = rig.tokenizer.special_token_id("<|im_end|>").expect("a token");

        // The model opens the call inside its thinking, or closes the
        // thinking first as the template would have it.
        let inside = format!("{REASONING}\n\n{call}");
        let after = format!("{REASONING}{}{call}", thinking.end);
        let mut trips = Vec::new();
        for said in [&inside, &after] {
            let mut generated = rig.tokens(said);
            generated.push(end);
            let (reasoning, content, calls) = rig.sorted(&format, &generated);
            assert_eq!((reasoning.as_str(), content.as_str()), (REASONING, ""), "{name}");
            assert_eq!(calls, [("get_weather".to_owned(), ARGUMENTS.to_owned())], "{name}");

            // The client sends the reply back with the result of the call.
            let mut reply = Message::new("assistant", content);
            reply.reasoning_content = reasoning;
            reply.tool_calls = vec![ares_api::ToolCall {
                id: Some("call_1".into()),
                name: calls[0].0.clone(),
                arguments: serde_json::from_str(&calls[0].1).unwrap(),
            }];
            let mut result = Message::new("tool", "12 degrees");
            result.tool_call_id = "call_1".into();
            let next_text = rig.render(&[question.clone(), reply, result]);
            let next = rig
                .tokenizer
                .encode(&next_text, EncodeOptions { add_special: true, parse_special: true });
            let sequence: Vec<u32> = prompt.iter().chain(&generated).copied().collect();
            let kept = sequence.iter().zip(&next).take_while(|(a, b)| a == b).count();
            trips.push((next_text, sequence.len(), kept));
        }

        // Either way the turn stands in the next prompt as the template
        // writes a call after thinking: the block closed, then the call.
        let turn = format!("{}{REASONING}{}{call}<|im_end|>\n", thinking.start, thinking.end);
        assert!(trips[0].0.contains(&turn), "{name}: {}", trips[0].0);
        assert_eq!(trips[0].0, trips[1].0, "{name}: one prompt for both replies");
        assert!(trips[0].0.ends_with(&thinking.prompt_on), "{name}");

        // A reply that closed its thinking is repeated by the next prompt,
        // all of it. One that did not is repeated up to the end of its
        // reasoning: from the white space before the marker on the template
        // writes the closing tag, and the call is computed again.
        let (_, closed_len, closed_kept) = trips[1];
        assert_eq!(closed_kept, closed_len, "{name}: the closed reply is repeated");
        let (_, open_len, open_kept) = trips[0];
        // A reply inside its thinking is repeated through its reasoning. The
        // next prompt writes the closing tag right after the reasoning, while
        // the reply went on with a blank line: a tokenizer that merges the two
        // newlines into one token shares none of them; a byte-level one shares
        // the first newline.
        let generated_text = format!("{REASONING}\n\n{call}");
        let next_tail = trips[0].0.strip_prefix(&prompt_text).unwrap_or(&trips[0].0);
        let shared = rig
            .tokens(&generated_text)
            .iter()
            .zip(&rig.tokens(next_tail))
            .take_while(|(a, b)| a == b)
            .count();
        assert_eq!(open_kept, prompt.len() + shared, "{name}");
        eprintln!(
            "{name}: a call inside the thinking: {} of {} generated tokens are computed again",
            open_len - open_kept,
            open_len - prompt.len()
        );
    }
}
