//! The `joyai-llm` tokenizer of DeepSeek-V4.1 against llama.cpp's results.
//!
//! The phrases are in `tests/joyai_phrases.jsonl`, one JSON object per line
//! (`name` and `text`). The golden `tests/golden/joyai_ids.txt` was written by
//! llama.cpp's `llama-tokenize` with the vocabulary of the DeepSeek-V4.1 GGUF
//! header (see `tests/golden/generate_joyai.py`). It has one line per phrase
//! and mode, `name TAB mode TAB ids`, where `mode` is `special` (control tokens
//! are parsed, as chat prompts need) or `plain`, and the ids are separated by
//! spaces. Both modes use no BOS token (`--no-bos`).
//!
//! The golden test needs the model file named by `ARES_TEST_DEEPSEEK41` (a
//! DeepSeek-V4.1 file or its metadata-only first part); without it the test
//! says so and passes:
//!
//! ```text
//! ARES_TEST_DEEPSEEK41=/path/to/DeepSeek-V4.1-Flash-...-00001-of-00005.gguf \
//!     cargo test -p ares-tokenizer --test joyai
//! ```
//!
//! With `ARES_TEST_LLAMA_TOKENIZE` set as well, a second test asks
//! `llama-tokenize` itself. That program refuses a split GGUF whose other parts
//! are missing, so for a metadata-only split header use a single-file copy
//! (the same metadata with `split.count` set to 1) as the model file.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use ares_gguf::Gguf;
use ares_tokenizer::{EncodeOptions, Tokenizer};

#[derive(Clone)]
struct Phrase {
    name: String,
    text: String,
}

fn phrases() -> Vec<Phrase> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/joyai_phrases.jsonl");
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            Phrase {
                name: value["name"].as_str().unwrap().to_owned(),
                text: value["text"].as_str().unwrap().to_owned(),
            }
        })
        .collect()
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

/// Random texts from awkward pieces, for the comparison with `llama-tokenize`.
fn generated_phrases() -> Vec<Phrase> {
    let pieces = [
        "a",
        "The",
        " Straße",
        "é",
        "e\u{301}",
        "\u{0001}",
        "\u{0007}",
        "\u{001b}",
        "\u{007f}",
        "\u{0080}",
        "\u{200b}",
        "\u{feff}",
        "\u{0378}",
        "\u{e000}",
        "\u{200d}",
        "😀",
        "€",
        "—",
        "«",
        "»",
        "\"",
        "'",
        "'s",
        "123",
        "4567",
        "½",
        "١٢٣",
        "漢字",
        "こんにちは",
        "カタカナ",
        "，",
        "。",
        "\n",
        "\r\n",
        "\n\n",
        " ",
        "  ",
        "\t",
        "\u{a0}",
        "\u{3000}",
        "\u{2028}",
        "\u{85}",
        "\u{0b}",
        "\u{0c}",
        "!",
        "?",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "/",
        "\\",
        "|",
        "~",
        "@",
        "#",
        "$",
        "%",
        "^",
        "&",
        "*",
        "+",
        "-",
        "=",
        "<",
        ">",
        ".",
        ",",
        ";",
        ":",
        "_",
        "`",
        "<｜begin▁of▁sentence｜>",
        "<｜User｜>",
        "<｜tool▁sep｜>",
        "function",
        "get_weather",
        "v1.2.3",
        "fooBar",
        "XMLHttpRequest",
        "«abc",
        "€abc",
        "\u{0001}abc",
        "a\u{0001}b",
    ];
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    (0..80)
        .map(|i| {
            let mut text = String::new();
            for _ in 0..1 + next(24) {
                text.push_str(pieces[next(pieces.len())]);
            }
            Phrase { name: format!("generated-{i}"), text }
        })
        .collect()
}

fn options(special: bool) -> EncodeOptions {
    EncodeOptions { add_special: false, parse_special: special }
}

struct Model {
    gguf: Gguf,
    tokenizer: Tokenizer,
}

fn model() -> Option<Model> {
    let Some(path) = std::env::var_os("ARES_TEST_DEEPSEEK41") else {
        eprintln!(
            "skipped: set ARES_TEST_DEEPSEEK41=<DeepSeek-V4.1.gguf> to compare the \
             joyai-llm tokenizer with llama.cpp"
        );
        return None;
    };
    let gguf = Gguf::open_alone(&path).unwrap();
    assert_eq!(gguf.str("tokenizer.ggml.pre"), Some("joyai-llm"));
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    Some(Model { gguf, tokenizer })
}

#[test]
fn joyai_matches_llama_cpp_golden() {
    let Some(Model { tokenizer, .. }) = model() else { return };
    let phrases = phrases();
    assert!(phrases.len() >= 20, "the phrase list has {} phrases", phrases.len());
    let golden = std::fs::read_to_string(golden_dir().join("joyai_ids.txt")).unwrap();
    let mut expected = std::collections::HashMap::new();
    for line in golden.lines() {
        let mut fields = line.splitn(3, '\t');
        let (name, mode, ids) =
            (fields.next().unwrap(), fields.next().unwrap(), fields.next().unwrap());
        let ids: Vec<u32> = ids.split_whitespace().map(|id| id.parse().unwrap()).collect();
        expected.insert((name.to_owned(), mode == "special"), ids);
    }
    assert_eq!(expected.len(), phrases.len() * 2, "the golden file is for these phrases");
    let mut total = 0;
    for phrase in &phrases {
        for special in [true, false] {
            let want = &expected[&(phrase.name.clone(), special)];
            let got = tokenizer.encode(&phrase.text, options(special));
            assert_eq!(&got, want, "{} (special tokens parsed: {special})", phrase.name);
            assert_eq!(
                tokenizer.decode(&got, true).unwrap(),
                phrase.text.as_bytes(),
                "{} (special tokens parsed: {special}) decodes back",
                phrase.name
            );
            total += got.len();
        }
    }
    eprintln!("joyai_ids.txt: {} phrases, {total} token ids equal to llama.cpp's", phrases.len());
}

#[test]
fn joyai_agrees_with_llama_tokenize() {
    let Some(binary) = std::env::var_os("ARES_TEST_LLAMA_TOKENIZE") else {
        eprintln!(
            "skipped: set ARES_TEST_LLAMA_TOKENIZE=<llama-tokenize> and \
             ARES_TEST_DEEPSEEK41=<model.gguf> to compare with the program"
        );
        return;
    };
    let Some(Model { gguf, tokenizer }) = model() else { return };
    let model_path = gguf.path(0);
    let work: Vec<(Phrase, bool)> = phrases()
        .into_iter()
        .chain(generated_phrases())
        .flat_map(|phrase| [(phrase.clone(), true), (phrase, false)])
        .collect::<Vec<_>>();
    let work = std::sync::Mutex::new(work);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let Some((phrase, special)) = work.lock().unwrap().pop() else { break };
                    let want =
                        run_llama_tokenize(Path::new(&binary), model_path, &phrase.text, special);
                    let got = tokenizer.encode(&phrase.text, options(special));
                    assert_eq!(got, want, "{} (special tokens parsed: {special})", phrase.name);
                }
            });
        }
    });
}

fn run_llama_tokenize(binary: &Path, model: &Path, text: &str, special: bool) -> Vec<u32> {
    let mut command = Command::new(binary);
    command.arg("-m").arg(model).args([
        "--ids",
        "--no-escape",
        "--log-disable",
        "--no-bos",
        "--stdin",
    ]);
    if !special {
        command.arg("--no-parse-special");
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("CUDA_VISIBLE_DEVICES", "")
        .spawn()
        .expect("run llama-tokenize");
    child.stdin.take().unwrap().write_all(text.as_bytes()).expect("write the prompt");
    let out = child.wait_with_output().expect("wait for llama-tokenize");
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
}
