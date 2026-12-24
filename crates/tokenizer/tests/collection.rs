//! llama.cpp's collection of chat templates (`tests/templates/`, see the README there).
//!
//! Two lists say how far the dialect reaches, so that a change of it shows here: the templates
//! that do not load, each with what it uses, and the prompts that differ from llama.cpp's, each
//! with why. Every other template loads and gives llama.cpp's prompts for the conversations of
//! `golden/collection_requests.jsonl`, and refuses those llama.cpp refuses
//! (`golden/collection.txt`, written by `golden/generate_collection.py`).

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use ares_api::Json;
use ares_tokenizer::{ChatOptions, ChatTemplate, Message};
use common::{fnv1a, get, request};

/// The templates that do not load, and the reason their error gives.
const REFUSED: &[(&str, &str)] = &[
    // It means the key `items` of a JSON schema and gets the method, in Python as in llama.cpp.
    ("CohereForAI-c4ai-command-r-plus-tool_use.jinja", "reading '.items' without calling it"),
    // They keep the ids of open calls in a list that `append` and `pop` change. Values here do
    // not change.
    ("Kimi-K2-Instruct.jinja", "the method '.append()'"),
    ("Kimi-K2-Thinking.jinja", "the method '.append()'"),
    // It writes the time of day into every prompt, from a variable that the caller must set.
    ("fireworks-ai-llama-3-firefunction-v2.jinja", "'datetime', which depends on the clock"),
];

/// The conversations a template renders otherwise than llama.cpp, by their labels, and why.
const DIFFERENT: &[(&str, &[&str], &str)] = &[
    (
        "meetkai-functionary-medium-v3.2.jinja",
        &["calls"],
        "`{'y': 'a\\nb'}|string`: the line break is escaped as in Python, llama.cpp writes it",
    ),
    (
        "meta-llama-Llama-3.2-3B-Instruct.jinja",
        &["chat", "tools", "thinking", "no thinking", "one side"],
        CLOCK,
    ),
    (
        "muse-glimmer-1.5.jinja",
        &["chat", "tools", "calls", "thinking", "no thinking", "one side"],
        CLOCK,
    ),
    ("muse-glimmer.jinja", &["tools", "thinking", "no thinking", "one side"], CLOCK),
    ("muse-spark.jinja", &["chat", "tools", "calls", "thinking", "no thinking", "one side"], CLOCK),
];
const CLOCK: &str = "it asks `strftime_now is defined` and goes without today's date";

fn tests_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests")
}

/// The names and texts of the templates, by name.
fn templates() -> Vec<(String, String)> {
    let mut found: Vec<_> = std::fs::read_dir(tests_dir().join("templates"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "jinja"))
        .map(|path| {
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            (name, std::fs::read_to_string(path).unwrap())
        })
        .collect();
    found.sort();
    found
}

#[test]
fn loads_the_templates_the_list_says() {
    let mut refused = Vec::new();
    for (name, source) in templates() {
        if let Err(error) = ChatTemplate::new(&source, "", "") {
            refused.push((name, error.to_string()));
        }
    }
    let list: String =
        refused.iter().map(|(name, error)| format!("    ({name:?}, {error:?}),\n")).collect();
    let as_listed = refused.len() == REFUSED.len()
        && refused
            .iter()
            .zip(REFUSED)
            .all(|((name, error), (listed, why))| name == listed && error.contains(why));
    assert!(as_listed, "the templates that do not load are now:\n{list}");
}

/// The date of today, in the forms the templates write it.
fn today() -> Vec<String> {
    ["%Y-%m-%d", "%d %b %Y", "%B %d, %Y"]
        .iter()
        .map(|form| {
            ChatTemplate::new(&format!("{{{{ strftime_now('{form}') }}}}"), "", "")
                .unwrap()
                .render(&[Message::new("user", "x")], &[], &ChatOptions::default())
                .unwrap()
        })
        .collect()
}

#[test]
fn renders_the_collection_as_llama_cpp_does() {
    let golden = tests_dir().join("golden");
    let requests: Vec<Json> = std::fs::read_to_string(golden.join("collection_requests.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let label = |request: &Json| match get(request, "label") {
        Some(Json::String(label)) => label.clone(),
        other => panic!("a request has a label, not {other:?}"),
    };
    let expected: BTreeMap<String, Vec<String>> =
        std::fs::read_to_string(golden.join("collection.txt"))
            .unwrap()
            .lines()
            .map(|line| {
                let mut fields = line.split('\t').map(str::to_owned);
                (fields.next().unwrap(), fields.collect())
            })
            .collect();
    let templates = templates();
    assert_eq!(expected.len(), templates.len(), "collection.txt is for these templates");

    // A prompt to look at: ARES_SHOW_TEMPLATE='name|label'.
    let show = std::env::var("ARES_SHOW_TEMPLATE").unwrap_or_default();
    let mut different = Vec::new();
    let mut same = 0;
    for (name, source) in &templates {
        let Ok(template) = ChatTemplate::new(source, "", "") else { continue };
        let mut labels = Vec::new();
        for (body, want) in requests.iter().zip(&expected[name]) {
            let (messages, tools, mut options) = request(body).unwrap().unwrap();
            if let Some(Json::Bool(false)) = get(body, "enable_thinking") {
                options.enable_thinking = false;
            }
            let before = today();
            let got = template.render(&messages, &tools, &options);
            if show == format!("{name}|{}", label(body)) {
                println!("{}", got.clone().unwrap_or_else(|error| error.to_string()));
            }
            let hash = got.map_or("-".to_owned(), |prompt| {
                let prompt = before.iter().fold(prompt, |text, date| text.replace(date, "<date>"));
                format!("{:016x}", fnv1a(prompt.as_bytes()))
            });
            if hash == *want {
                same += 1;
            } else {
                labels.push(label(body));
            }
        }
        if !labels.is_empty() {
            different.push((name.clone(), labels));
        }
    }
    let list: String = different
        .iter()
        .map(|(name, labels)| format!("    ({name:?}, &{labels:?}, \"\"),\n"))
        .collect();
    let as_listed = different.len() == DIFFERENT.len()
        && different
            .iter()
            .zip(DIFFERENT)
            .all(|((name, labels), (listed, known, _))| name == listed && labels == known);
    assert!(as_listed, "{same} prompts are llama.cpp's; those that are not are now:\n{list}");
}
