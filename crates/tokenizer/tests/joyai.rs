//! The `joyai-llm` pre-tokenizer of DeepSeek-V4.1 and its token ids against
//! llama.cpp's results.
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
//! ARES_TEST_DEEPSEEK41=/path/to/DeepSeek-V4.1-Flash-...-00001-of-00006.gguf \
//!     cargo test -p ares-tokenizer --test joyai
//! ```
//!
//! The test of the words the pre-tokenizer cuts always runs, on the tiny
//! tokenizer with the pre-tokenizer of the table.

use std::collections::HashMap;
use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_tokenizer::{EncodeOptions, Tokenizer};

mod common;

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

fn options(special: bool) -> EncodeOptions {
    EncodeOptions { add_special: false, parse_special: special }
}

fn model() -> Option<Tokenizer> {
    let Some(path) = std::env::var_os("ARES_TEST_DEEPSEEK41") else {
        eprintln!(
            "skipped: set ARES_TEST_DEEPSEEK41=<DeepSeek-V4.1.gguf header> to compare the \
             joyai-llm tokenizer with llama.cpp"
        );
        return None;
    };
    let gguf = Gguf::open_alone(&path).unwrap();
    assert_eq!(gguf.str("tokenizer.ggml.pre"), Some("joyai-llm"));
    Some(Tokenizer::from_gguf(&gguf).unwrap())
}

#[test]
fn joyai_matches_llama_cpp_golden() {
    let Some(tokenizer) = model() else { return };
    let phrases = phrases();
    assert!(phrases.len() >= 20, "the phrase list has {} phrases", phrases.len());
    let golden = std::fs::read_to_string(golden_dir().join("joyai_ids.txt")).unwrap();
    let mut expected = HashMap::new();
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

/// The words `joyai-llm` cuts the text into, in order: digits in threes, then
/// runs of CJK, then the DeepSeek-V3 word pattern. Small cases worked out by
/// hand from the three expressions of the model's `tokenizer.json`, which
/// llama.cpp runs in `unicode_regex_split_custom_digits`,
/// `unicode_regex_split_custom_cjk` and the DeepSeek-V3 expression.
#[test]
fn joyai_cuts_text_as_its_three_patterns_do() {
    let tokenizer = common::tiny().pre("joyai-llm").load("joyai-words").unwrap();
    let words = |text: &str| -> Vec<String> {
        tokenizer
            .pre_tokenize(text)
            .into_iter()
            .map(|word| String::from_utf8(word).unwrap())
            .collect()
    };
    let expect = |text: &str, want: &[&str]| {
        let want: Vec<String> = want.iter().map(|word| (*word).to_owned()).collect();
        assert_eq!(words(text), want, "{text:?}");
    };

    // Empty text and white space at the ends.
    assert!(words("").is_empty());
    expect(" ", &[" "]);
    expect("abc   ", &["abc", "   "]);
    expect("   abc", &["  ", " abc"]);
    expect("  \n  abc", &["  \n", " ", " abc"]);

    // Digits in threes from the left, of any script.
    expect("0", &["0"]);
    expect("1234", &["123", "4"]);
    expect("1234567", &["123", "456", "7"]);
    expect("x12345y", &["x", "123", "45", "y"]);
    expect("١٢٣٤", &["١٢٣", "٤"]);
    expect("1.2.3", &["1", ".", "2", ".", "3"]);

    // Chinese and Japanese runs beside Latin text stay whole and apart.
    expect("中文abc漢字", &["中文", "abc", "漢字"]);
    expect(
        "DeepSeekV4中文2024年テスト123abc漢字",
        &["DeepSeekV", "4", "中文", "202", "4", "年テスト", "123", "abc", "漢字"],
    );
    expect("こんにちは世界", &["こんにちは世界"]);
    expect("カタカナとひらがな", &["カタカナとひらがな"]);

    // Punctuation before letters is one word; other punctuation follows the
    // punctuation alternative.
    expect("!abc", &["!abc"]);
    expect("a !abc", &["a", " !", "abc"]);
    expect("a!b", &["a", "!b"]);
    expect("x = (y);\n", &["x", " =", " (", "y", ");\n"]);
    expect("a ! b", &["a", " !", " b"]);
    expect("a  \n b", &["a", "  \n", " b"]);

    // A control character can stand before letters; a byte that is no text
    // becomes U+FFFD, which is a symbol and a word of its own.
    expect("a\u{0001}b", &["a", "\u{0001}b"]);
    expect("a\u{FFFD}b", &["a", "\u{FFFD}", "b"]);
    let invalid = tokenizer.pre_tokenize(b"a\xFFb");
    assert_eq!(invalid, [b"a".to_vec(), b"\xEF\xBF\xBD".to_vec(), b"b".to_vec()]);
}
