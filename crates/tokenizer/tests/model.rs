//! The tokenizer of a real model against llama.cpp's results.
//!
//! These tests need a model file, so they run only when `ARES_TEST_QWEN38_27B` (a
//! Qwen3.8-27B file) or `ARES_TEST_QWEN4_35B` (Qwen4-35B-A3B: the first part of
//! its file, or any file with its vocabulary) names one, for each model named, and say
//! so otherwise:
//!
//! ```text
//! ARES_TEST_QWEN38_27B=/path/to/Qwen3.8-27B-UD-Q4_K_S.gguf \
//!     cargo test -p ares-tokenizer --test model
//! ```
//!
//! The expected results are in `tests/golden/`, written by llama.cpp's own tools (see
//! `generate.py` and `generate_chat.py` there). With `ARES_TEST_LLAMA_TOKENIZE` set to
//! a working `llama-tokenize` as well, one test asks the program itself.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ares_api::{Json, Tool, ToolCall};
use ares_gguf::Gguf;
use ares_tokenizer::{ChatOptions, EncodeOptions, Message, TokenKind, Tokenizer};

mod common;

/// A model file the environment names, and the golden token ids of its vocabulary.
struct Model {
    gguf: Gguf,
    tokenizer: Tokenizer,
    /// The pre-tokenizer its file names (`tokenizer.ggml.pre`).
    pre: &'static str,
    /// The file in `tests/golden` with llama.cpp's ids of the corpus for its vocabulary.
    ids: &'static str,
}

fn models() -> Vec<Model> {
    let named = [
        ("ARES_TEST_QWEN38_27B", "qwen35", "qwen35_ids.txt"),
        ("ARES_TEST_QWEN4_35B", "qwen4", "qwen4_ids.txt"),
        ("ARES_TEST_MUSE", "inkling2", "inkling2_ids.txt"),
    ];
    let mut found = Vec::new();
    for (variable, pre, ids) in named {
        let Some(path) = std::env::var_os(variable) else {
            eprintln!(
                "skipped for {pre}: set {variable}=<model.gguf> to compare a real tokenizer with \
                 llama.cpp"
            );
            continue;
        };
        let gguf = Gguf::open(&path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        found.push(Model { gguf, tokenizer, pre, ids });
    }
    found
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn corpus() -> Vec<(String, Vec<u8>)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/corpus");
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    files
        .into_iter()
        .map(|path| {
            (path.file_name().unwrap().to_str().unwrap().to_owned(), std::fs::read(&path).unwrap())
        })
        .collect()
}

fn options(special: bool) -> EncodeOptions {
    EncodeOptions { add_special: false, parse_special: special }
}

#[test]
fn gives_the_token_ids_of_llama_cpp_for_the_corpus() {
    for model in models() {
        token_ids_of_llama_cpp(&model.tokenizer, model.ids);
    }
}

fn token_ids_of_llama_cpp(tokenizer: &Tokenizer, ids: &str) {
    let golden = std::fs::read_to_string(golden_dir().join(ids)).unwrap();
    let mut expected: HashMap<(String, bool), Vec<u32>> = HashMap::new();
    for line in golden.lines() {
        let mut fields = line.splitn(3, '\t');
        let (name, mode, ids) =
            (fields.next().unwrap(), fields.next().unwrap(), fields.next().unwrap());
        let ids = ids.split_whitespace().map(|id| id.parse().unwrap()).collect();
        expected.insert((name.to_owned(), mode == "special"), ids);
    }
    let files = corpus();
    assert_eq!(expected.len(), files.len() * 2, "the golden file is for this corpus");
    let mut tokens = 0;
    for (name, text) in &files {
        for special in [true, false] {
            let want = &expected[&(name.clone(), special)];
            let got = tokenizer.encode(text, options(special));
            assert_eq!(&got, want, "{name} (special tokens parsed: {special})");
            tokens += got.len();
        }
    }
    eprintln!("{ids}: {} files, {tokens} token ids equal to llama.cpp's", files.len());
}

#[test]
fn decodes_the_corpus_to_the_text_it_came_from() {
    for Model { tokenizer, .. } in models() {
        decodes_the_corpus(&tokenizer);
    }
    decodes_the_corpus(&common::synthetic_qwen35());
}

fn decodes_the_corpus(tokenizer: &Tokenizer) {
    for (name, text) in corpus() {
        for special in [true, false] {
            let ids = tokenizer.encode(&text, options(special));
            let back = tokenizer.decode(&ids, true).unwrap();
            if std::str::from_utf8(&text).is_ok() {
                assert_eq!(back, text, "{name}");
            } else {
                // The bytes that start no character came back as U+FFFD (the surrogates, which
                // strict UTF-8 refuses but llama.cpp accepts, came back as they were); what
                // is left encodes to the same tokens.
                assert_ne!(back, text, "{name}");
                assert_eq!(tokenizer.encode(&back, options(special)), ids, "{name}");
            }
        }
    }
}

#[test]
fn knows_the_vocabulary_of_the_qwen_models() {
    for model in models() {
        knows_the_vocabulary(&model);
    }
}

fn knows_the_vocabulary(model: &Model) {
    let (gguf, tokenizer) = (&model.gguf, &model.tokenizer);
    assert_eq!(gguf.str("tokenizer.ggml.pre"), Some(model.pre));
    if model.pre == "inkling2" {
        assert_eq!(tokenizer.n_tokens(), 202_048);
        assert!(tokenizer.adds_bos() && !tokenizer.adds_eos());
        let special = tokenizer.special_tokens();
        assert_eq!((special.bos, special.eos), (Some(200_000), Some(200_001)));
        assert_eq!(tokenizer.kind(0), Some(TokenKind::Normal));
        return;
    }
    assert_eq!(tokenizer.n_tokens(), 248_320);
    assert!(!tokenizer.adds_bos() && !tokenizer.adds_eos());
    let id = |text| tokenizer.special_token_id(text).unwrap();
    let (start, end, endoftext) = (id("<|im_start|>"), id("<|im_end|>"), id("<|endoftext|>"));
    assert_eq!((start, end, endoftext), (248_045, 248_046, 248_044));
    let special = tokenizer.special_tokens();
    assert_eq!(special.eos, Some(end));
    assert_eq!(special.eot, Some(end));
    assert_eq!(special.fim_prefix, Some(id("<|fim_prefix|>")));
    assert!(tokenizer.is_end_of_generation(end) && tokenizer.is_end_of_generation(endoftext));
    assert!(!tokenizer.is_end_of_generation(start));
    assert_eq!(tokenizer.kind(start), Some(TokenKind::Control));
    // Qwen4 makes the tags of thinking and of tool calls control tokens, Qwen3.5 user defined.
    let tag = if model.pre == "qwen4" { TokenKind::Control } else { TokenKind::UserDefined };
    for text in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
        assert_eq!(tokenizer.kind(id(text)), Some(tag), "{text}");
    }
    assert_eq!(tokenizer.kind(248_077), Some(TokenKind::Unused));
    assert_eq!(tokenizer.kind(0), Some(TokenKind::Normal));
    // The user defined tags are found without asking, the control tokens only on request.
    let text = "<think>x</think><|im_end|>";
    assert_eq!(tokenizer.encode(text, options(true)), [id("<think>"), 87, id("</think>"), end]);
    let plain = tokenizer.encode(text, options(false));
    assert!(!plain.contains(&end));
    assert_eq!(plain.contains(&id("<think>")), tag == TokenKind::UserDefined);
}

fn get<'a>(json: &'a Json, key: &str) -> Option<&'a Json> {
    match json {
        Json::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn string(json: Option<&Json>) -> Option<String> {
    match json {
        Some(Json::String(s)) => Some(s.clone()),
        _ => None,
    }
}

/// What a request asks a template to render.
type Asked = (Vec<Message>, Vec<Tool>, ChatOptions);

/// The messages, tools and options of a request in the shape of the OpenAI API. `None` for a
/// request that has no counterpart here (images), `Some(Err)` for one the server refuses before
/// the template (arguments of a call that are not JSON).
fn request(body: &Json) -> Option<Result<Asked, String>> {
    let Some(Json::Array(list)) = get(body, "messages") else { return None };
    let mut messages = Vec::new();
    for item in list {
        let mut message = Message { role: string(get(item, "role"))?, ..Message::default() };
        match get(item, "content") {
            Some(Json::String(text)) => message.content = text.clone(),
            // Text parts are joined as they are, as the server joins the parts of a message
            // without images (`openai/request.rs`, `content`) and as the template joins them in
            // llama.cpp; a part of another kind (an image) has no counterpart here.
            Some(Json::Array(parts)) => {
                for part in parts {
                    match (get(part, "type"), get(part, "text")) {
                        (Some(Json::String(kind)), Some(Json::String(text))) if kind == "text" => {
                            message.content.push_str(text)
                        }
                        _ => return None,
                    }
                }
            }
            _ => {}
        }
        if let Some(Json::Array(calls)) = get(item, "tool_calls") {
            for call in calls {
                let function = get(call, "function")?;
                let arguments = match get(function, "arguments")? {
                    Json::String(text) => match serde_json::from_str(text) {
                        Ok(arguments) => arguments,
                        Err(e) => return Some(Err(format!("arguments that are not JSON: {e}"))),
                    },
                    other => other.clone(),
                };
                message.tool_calls.push(ToolCall {
                    id: string(get(call, "id")),
                    name: string(get(function, "name"))?,
                    arguments,
                });
            }
        }
        message.reasoning_content = string(get(item, "reasoning_content")).unwrap_or_default();
        message.name = string(get(item, "name")).unwrap_or_default();
        message.tool_call_id = string(get(item, "tool_call_id")).unwrap_or_default();
        messages.push(message);
    }
    let mut tools = Vec::new();
    if let Some(Json::Array(list)) = get(body, "tools") {
        for tool in list {
            let function = get(tool, "function")?;
            tools.push(Tool {
                name: string(get(function, "name"))?,
                description: string(get(function, "description")).unwrap_or_default(),
                parameters: get(function, "parameters").cloned().unwrap_or(Json::Object(vec![])),
            });
        }
    }
    let mut options = ChatOptions::default();
    if let Some(Json::Bool(false)) = get(body, "add_generation_prompt") {
        options.add_generation_prompt = false;
    }
    if let Some(Json::Object(kwargs)) = get(body, "chat_template_kwargs") {
        for (key, value) in kwargs {
            if let (true, Json::Bool(on)) = (key == "enable_thinking", value) {
                options.enable_thinking = *on;
            }
            options.variables.push((key.clone(), value.clone()));
        }
    }
    Some(Ok((messages, tools, options)))
}

fn dump(json: &Json) -> String {
    serde_json::to_string(json).unwrap()
}

/// llama.cpp's prompt as Ares renders it: the one intended difference is an integer above
/// `i64::MAX`, which llama.cpp's templates see wrapped to a negative `i64` and Ares's see
/// exactly (the `i64::MAX` rule of `ares_api::Json`, `crates/api/src/json.rs`). Each such
/// integer of the request has its wrapped text in `want` replaced by its exact text.
fn exact_big_integers(want: &str, body: &Json) -> String {
    fn walk(json: &Json, found: &mut Vec<u64>) {
        match json {
            Json::Uint(u) => found.push(*u),
            Json::Array(items) => items.iter().for_each(|item| walk(item, found)),
            Json::Object(members) => members.iter().for_each(|(_, value)| walk(value, found)),
            _ => {}
        }
    }
    let mut big = Vec::new();
    walk(body, &mut big);
    big.iter()
        .fold(want.to_owned(), |want, &u| want.replace(&(u as i64).to_string(), &u.to_string()))
}

/// FNV-1a over the bytes, which names the fixture of a template.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01B3))
}

/// llama.cpp defines `strftime_now` and Ares leaves it undefined (`ChatTemplate`): a template
/// that writes a clock line only inside `if strftime_now is defined` therefore has that
/// paragraph in llama.cpp's prompt and not in Ares's. Drop the clock paragraphs from
/// llama.cpp's prompt before comparing a template that uses `strftime_now`.
fn without_clock(want: &str, template: &str) -> String {
    if !template.contains("strftime_now") {
        return want.to_owned();
    }
    let mut out = want.to_owned();
    while let Some(at) = out.find("Current date: ") {
        let line_end = out[at..].find('\n').map_or(out.len(), |n| at + n + 1);
        let end = if out[line_end..].starts_with('\n') { line_end + 1 } else { line_end };
        out.replace_range(at..end, "");
    }
    out
}

#[test]
fn renders_the_prompts_of_llama_cpp() {
    for Model { gguf, tokenizer, .. } in models() {
        renders_the_prompts(&gguf, &tokenizer);
    }
    // The synthetic byte-level qwen35 file carries the same template, so the
    // golden fixture of its hash runs without a real model file.
    let (_file, gguf, tokenizer) = common::synthetic_qwen35_parts();
    renders_the_prompts(&gguf, &tokenizer);
}

fn renders_the_prompts(gguf: &Gguf, tokenizer: &Tokenizer) {
    let template = gguf.str("tokenizer.chat_template").expect("the model has a chat template");
    let name = format!("chat_{:016x}.jsonl", fnv1a(template.as_bytes()));
    let path = golden_dir().join(&name);
    let Ok(golden) = std::fs::read_to_string(&path) else {
        eprintln!(
            "skipped: no fixture {name} for this model's chat template (see tests/golden/generate_chat.py)"
        );
        return;
    };
    let (mut rendered, mut refused) = (0, 0);
    for (n, line) in golden.lines().enumerate() {
        let case: Json = serde_json::from_str(line).unwrap();
        let body = get(&case, "request").unwrap();
        let ours = request(body).map(|asked| {
            asked.and_then(|(m, t, o)| tokenizer.render_chat(&m, &t, &o).map_err(|e| e.to_string()))
        });
        match (get(&case, "prompt"), &ours) {
            (Some(Json::String(want)), Some(Ok(got))) => {
                let want = without_clock(&exact_big_integers(want, body), template);
                assert_eq!(got, &want, "request {n}: {}", dump(body));
                rendered += 1;
            }
            (None, Some(Err(_))) => refused += 1,
            // A request with an image: llama.cpp refuses it as well, without a multimodal projector.
            (None, None) => refused += 1,
            (want, got) => panic!("request {n}: llama.cpp {want:?}, here {got:?}: {}", dump(body)),
        }
    }
    assert!(rendered > 100 && refused > 0, "{rendered} prompts, {refused} refusals");
    eprintln!(
        "{name}: {rendered} prompts equal to llama.cpp's, {refused} conversations refused by both"
    );
}

/// Asks `llama-tokenize` itself, for a corpus of the files and of texts made up here.
#[test]
fn agrees_with_llama_tokenize() {
    let Some(binary) = std::env::var_os("ARES_TEST_LLAMA_TOKENIZE") else {
        eprintln!(
            "skipped: set ARES_TEST_LLAMA_TOKENIZE=<llama-tokenize> (and ARES_TEST_QWEN38_27B \
             or ARES_TEST_QWEN4_35B) to compare with the program"
        );
        return;
    };
    for Model { gguf, tokenizer, .. } in models() {
        agrees_with(Path::new(&binary), gguf.path(0), &tokenizer);
    }
}

fn agrees_with(binary: &Path, model_path: &Path, tokenizer: &Tokenizer) {
    let mut texts = corpus();
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    let pieces = [
        "the",
        " The",
        "Straße",
        " größer",
        "'s",
        "'LL",
        " don't",
        "123",
        " 4567",
        "\n",
        "\n\n ",
        "  ",
        "\t",
        "\r\n",
        "!!",
        " (",
        "));",
        "日本語",
        "😀",
        "👨‍👩‍👧",
        "e\u{301}",
        "\u{a0}",
        "\u{3000}",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</tool_call>",
        "\u{fffd}",
    ];
    for i in 0..60 {
        let mut text = Vec::new();
        for _ in 0..1 + next(40) {
            text.extend_from_slice(pieces[next(pieces.len())].as_bytes());
        }
        if i % 7 == 0 {
            text.push(0xFF); // invalid UTF-8 as well
            text.extend_from_slice(&[0xE2, 0x82]);
        }
        texts.push((format!("generated-{i}"), text));
    }

    let dir = common::TempDir::new("model-llama-tokenize");
    let run = |binary: &Path, name: &str, text: &[u8], special: bool| -> Vec<u32> {
        let file = dir.path().join(format!("{name}-{special}"));
        std::fs::write(&file, text).unwrap();
        let mut command = std::process::Command::new(binary);
        command
            .arg("-m")
            .arg(model_path)
            .args(["--ids", "--no-escape", "--log-disable", "--no-bos", "-f"])
            .arg(&file);
        if !special {
            command.arg("--no-parse-special");
        }
        // Only the vocabulary is read, and no GPU has any business here.
        let out = command.env("CUDA_VISIBLE_DEVICES", "").output().expect("run llama-tokenize");
        assert!(
            out.status.success(),
            "llama-tokenize failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        let inner = text.trim().trim_start_matches('[').trim_end_matches(']').trim();
        if inner.is_empty() {
            Vec::new()
        } else {
            inner.split(',').map(|id| id.trim().parse().unwrap()).collect()
        }
    };
    let work = std::sync::Mutex::new(
        texts.iter().flat_map(|t| [(t, true), (t, false)]).collect::<Vec<_>>(),
    );
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let Some(((name, text), special)) = work.lock().unwrap().pop() else { break };
                    assert_eq!(
                        tokenizer.encode(text, options(special)),
                        run(binary, name, text, special),
                        "{name} (special: {special})"
                    );
                }
            });
        }
    });
}
