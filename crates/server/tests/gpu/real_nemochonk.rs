//! The `ares` binary serving Mistral 5 Nano (NemoChonk-Nano-95B-A7B) over real sockets, on one device
//! and split by layers over two: the best tokens behind three short texts are llama.cpp's, it
//! answers in English and in German, writes code, calls a tool, and finds a fact near the start of
//! a prompt of 6000 tokens, past the 2048 cells a row of attention reads, also when that prompt comes
//! from the prompt cache.
//!
//! Needs `ARES_TEST_CUDA=1` and `ARES_TEST_MISTRAL5_NANO` (the first part of its split file). The
//! devices are `ARES_TEST_DEVICES` (default `0,1`), `ARES_TEST_MISTRAL5_RAM` is the RAM limit of its
//! servers (default `12G`; what the file has more is read from the drive), `ARES_TEST_PORT` the
//! first port (default 18720). The first load of the file reads a text to learn its experts.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_MISTRAL5_NANO=NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
//!     cargo test --release -p ares-server --test gpu real_nemochonk -- --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::common::model_file;
use crate::common::process::{Client, serve_model};
use serde_json::{Value, json};

/// How long a load or an answer may take where most of the file stays on the drive.
const SLOW: Duration = Duration::from_secs(900);

/// The rows whose best token may be another than llama.cpp's: near ties, of 57 rows. The two best of
/// such a row are within this many nats of each other there.
const TIES: usize = 3;
const TIE: f64 = 0.3;

/// The texts `ares-model` holds its reference to: their tokens, and llama.cpp's three largest logits
/// behind each (`crates/model/tests/golden/nemochonk-real.txt`).
type Text = (String, Vec<u32>, Vec<Vec<(u64, f64)>>);

fn texts() -> Vec<Text> {
    let mut texts: Vec<Text> = Vec::new();
    for line in include_str!("../../../model/tests/golden/nemochonk-real.txt").lines() {
        let Some((what, rest)) = line.split_once(' ') else { continue };
        if what == "text" {
            texts.push((rest.to_owned(), Vec::new(), Vec::new()));
            continue;
        }
        let Some((_, tokens, rows)) = texts.last_mut() else { continue };
        match what {
            "tokens" => *tokens = rest.split(' ').map(|id| id.parse().unwrap()).collect(),
            "logits" => {
                let words: Vec<&str> = rest.split(' ').skip(1).collect();
                let pairs = words.as_chunks::<2>().0.iter();
                rows.push(pairs.map(|p| (p[0].parse().unwrap(), p[1].parse().unwrap())).collect());
            }
            _ => {}
        }
    }
    texts
}

fn post(client: &Client, path: &str, body: &Value) -> Value {
    let reply = client.post(path, body);
    assert_eq!(reply.status, 200, "{path}: {}", reply.body);
    reply.json()
}

/// The best token behind each beginning of the texts, against llama.cpp's.
fn first_tokens(client: &Client, what: &str) {
    let (mut rows, mut other) = (0, 0);
    for (name, tokens, want) in texts() {
        for n in 2..=tokens.len() {
            // The server puts the first token, `<s>`, in front itself.
            let text = post(client, "/detokenize", &json!({ "tokens": tokens[1..n] }));
            let body = json!({ "prompt": text["content"], "max_tokens": 1, "temperature": 0,
                               "n_probs": 1 });
            let reply = post(client, "/v1/completions", &body);
            assert_eq!(reply["usage"]["prompt_tokens"], n, "{name}: the same tokens again");
            let got = reply["choices"][0]["logprobs"]["content"][0]["id"].as_u64().unwrap();
            rows += 1;
            let best = &want[n - 1];
            if got != best[0].0 {
                other += 1;
                let near = best.iter().find(|(token, _)| *token == got);
                assert!(
                    near.is_some_and(|(_, logit)| best[0].1 - logit < TIE),
                    "{what}, {name}, row {}: token {got}, llama.cpp has {best:?}",
                    n - 1
                );
            }
        }
    }
    eprintln!(
        "RES {what}: {other} of {rows} rows have another best token than llama.cpp, near ties"
    );
    assert!(rows > 50 && other <= TIES, "{what}: {other} of {rows}");
}

/// A greedy answer to `question`: its message, and the prompt's tokens from the cache.
fn ask(client: &Client, question: &str, extra: Value) -> (Value, u64) {
    let mut body = client.chat(question, json!({ "max_tokens": 1500, "temperature": 0 }));
    for (key, value) in extra.as_object().expect("an object") {
        body[key] = value.clone();
    }
    let reply = post(client, "/v1/chat/completions", &body);
    let cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    let message = reply["choices"][0]["message"].clone();
    eprintln!("RES {question:.60}: {}", message["content"]);
    (message, cached)
}

/// Whether the content of `message` has all of `words`, in any case of letters.
fn says(message: &Value, words: &[&str]) {
    let text = message["content"].as_str().unwrap_or_default().to_lowercase();
    for word in words {
        assert!(text.contains(word), "no {word:?} in {message}");
    }
    assert!(!text.contains("[think]"), "the thinking is handed apart: {message}");
}

/// Serves the model on `devices`, port `offset` of the suite's, and asks it everything.
fn answers(model: &Path, devices: &str, offset: u16) {
    let entries: String = (1..=260)
        .map(|n| {
            format!("Entry {n}: {} crates of rope went to Farrow; the carter noted fog.\n", n % 89)
        })
        .collect();
    let (before, after) = entries.split_at(entries.find("Entry 12:").expect("an entry"));
    let log_book = format!(
        "Here is the log book of a trading company.\n\n{before}Note by the harbour master: the key \
         to the north warehouse is kept under the blue lantern.\n{after}\nWhere is the key to the \
         north warehouse kept? Answer in one sentence."
    );
    let ram = std::env::var("ARES_TEST_MISTRAL5_RAM").unwrap_or_else(|_| "12G".to_owned());
    let port = crate::common::process::port(18720, offset);
    let server = serve_model(model, port, &["--devices", devices, "--ram", &ram], SLOW);
    first_tokens(&server, &format!("devices {devices}"));

    let (sky, _) = ask(&server, "Why is the sky blue at noon? Answer in two sentences.", json!({}));
    says(&sky, &["scatter", "blue"]);
    let (german, _) =
        ask(&server, "Erkl\u{e4}re in zwei S\u{e4}tzen, warum der Himmel blau ist.", json!({}));
    says(&german, &["licht", "blau"]);
    let code =
        "Write a Python function that returns the longest common prefix of a list of strings.";
    says(&ask(&server, code, json!({})).0, &["def ", "return", "prefix"]);

    let weather = json!([{ "type": "function", "function": {
        "name": "get_weather", "description": "The weather of a city now",
        "parameters": { "type": "object", "required": ["city"],
                        "properties": { "city": { "type": "string" } } } } }]);
    let (call, _) = ask(&server, "What is the weather in Hamburg?", json!({ "tools": weather }));
    let call = &call["tool_calls"][0]["function"];
    assert_eq!(call["name"], "get_weather", "{call}");
    assert!(call["arguments"].as_str().is_some_and(|a| a.contains("Hamburg")), "{call}");

    // The fact is some 200 tokens behind the start of about 6000.
    for again in [false, true] {
        let (found, cached) = ask(&server, &log_book, json!({}));
        says(&found, &["under the blue lantern"]);
        assert_eq!(cached > 5000, again, "{cached} tokens of the prompt from the cache");
    }
    server.stop();
}

fn model() -> Option<PathBuf> {
    model_file("ARES_TEST_MISTRAL5_NANO", "the first part of Mistral 5 Nano")
}

fn devices() -> String {
    std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned())
}

#[test]
fn mistral_5_nano_answers_on_one_device() {
    let Some(model) = model() else { return };
    answers(&model, devices().split(',').next().unwrap_or("0"), 0);
}

#[test]
fn mistral_5_nano_answers_split_by_layers() {
    let Some(model) = model() else { return };
    let devices = devices();
    if !devices.contains(',') {
        eprintln!("skipped: ARES_TEST_DEVICES names one device");
        return;
    }
    answers(&model, &devices, 1);
}
