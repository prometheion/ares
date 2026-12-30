//! The `ares` binary serving a dense Qwen4 (Q8 of `docs/dev/architecture/pipelines.md`): a
//! made-up `qwen4exp` file without experts (T1 at the kernels' sizes,
//! `ares_model::qwen4exp::synthetic::Shape::small_dense_kernels`) goes to the dense pipeline's
//! load, which says so in its log with its streams and its indexer's dense limit, and answers,
//! also a prompt past that limit (its rows read the cells the indexer selects). How close its
//! logits are to the CPU reference is judged in `ares-model` (`tests/qwen4_dense.rs`); its
//! weights are made up, so its text is not.
//!
//! Needs `ARES_TEST_CUDA=1`; `ARES_TEST_DEVICE` names the device (default 0), `ARES_TEST_PORT`
//! the first of the ports on 127.0.0.1 the tests listen on (default 18991).
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-server --test gpu real_qwen4_dense -- --test-threads=1 --nocapture
//! ```

use std::path::PathBuf;
use std::time::Duration;

use crate::common::process::serve_model;
use ares_model::qwen4exp::synthetic::{Shape, Synthetic};
use serde_json::json;

#[test]
fn a_dense_qwen4_loads_on_the_dense_pipeline_and_answers_past_its_dense_limit() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run this test");
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("real-qwen4-dense");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t1-kernels.gguf");
    // A byte-level vocabulary, which the server's tokenizer needs (`Shape::byte_vocab`): the
    // 256 bytes and a few control tokens.
    let shape = Shape { n_vocab: 288, byte_vocab: true, ..Shape::small_dense_kernels() };
    let model = Synthetic { shape, ..Synthetic::small(7) };
    std::fs::write(&path, model.bytes_merged(None, true)).unwrap();
    let device = std::env::var("ARES_TEST_DEVICE").unwrap_or_else(|_| "0".to_owned());
    let port = crate::common::process::port(18991, 0);
    let flags = ["--devices", &device, "--parallel", "2"];
    let mut server = serve_model(&path, port, &flags, Duration::from_secs(120));
    let log = server.logged().join("\n");
    eprintln!("RES load log:\n{log}");
    assert!(log.contains("on the dense pipeline"), "{log}");
    assert!(log.contains("a dense qwen4exp model"), "{log}");
    assert!(log.contains("in 3 streams (a mixer of rank 32)"), "{log}");
    assert!(log.contains("dense limit of"), "{log}");
    let client = &server;
    let ask = |prompt: &str, max_tokens: u32| {
        let body = json!({
            "model": client.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        });
        client.post("/v1/completions", &body)
    };
    let reply = ask("a b c d e f g h", 24);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let usage = &reply.json()["usage"];
    eprintln!("RES answer: {}", reply.body);
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0, "{}", reply.body);
    // The same prompt again: the same tokens (greedy).
    let again = ask("a b c d e f g h", 24);
    assert_eq!(again.json()["choices"][0]["text"], reply.json()["choices"][0]["text"]);
    // A prompt past the dense limit is read through the indexer's selection, and answered the
    // same way twice.
    let long = vec!["a"; 400].join(" ");
    let reply = ask(&long, 8);
    eprintln!("RES past the limit: {} {}", reply.status, reply.body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let prompt_tokens = reply.json()["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 131, "{prompt_tokens} tokens");
    let again = ask(&long, 8);
    assert_eq!(again.json()["choices"][0]["text"], reply.json()["choices"][0]["text"]);
}

/// T2 (`Shape::dense_35b`: Qwen4-35B-A3B's widths with a dense feed-forward part, four streams
/// of rank 256, the vocabulary of 248 320), written by `q4synth OUT dense-35b q4_k 1 bytes` with
/// a byte-level vocabulary, served by the `ares` binary: it loads on the dense pipeline and
/// answers a short prompt and one past its indexer's dense limit of 2051 cells, each the same
/// way twice. Skips unless `ARES_TEST_QWEN4_T2_BYTES` names the file.
#[test]
fn t2_answers_through_the_server_past_its_dense_limit() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run this test");
        return;
    }
    let Some(path) = std::env::var_os("ARES_TEST_QWEN4_T2_BYTES").map(PathBuf::from) else {
        eprintln!(
            "skipped: set ARES_TEST_QWEN4_T2_BYTES to T2's file with a byte-level vocabulary"
        );
        return;
    };
    let device = std::env::var("ARES_TEST_DEVICE").unwrap_or_else(|_| "0".to_owned());
    let port = crate::common::process::port(18991, 1);
    let flags = ["--devices", &device, "--parallel", "1"];
    let mut server = serve_model(&path, port, &flags, Duration::from_secs(600));
    let log = server.logged().join("\n");
    eprintln!("RES T2 load log:\n{log}");
    assert!(log.contains("on the dense pipeline"), "{log}");
    assert!(log.contains("in 4 streams (a mixer of rank 256)"), "{log}");
    let client = &server;
    let ask = |prompt: &str, max_tokens: u32| {
        let body = json!({
            "model": client.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        });
        client.post("/v1/completions", &body)
    };
    for prompt in ["a b c d e f g h".to_owned(), vec!["ab"; 1100].join(" ")] {
        let reply = ask(&prompt, 8);
        eprintln!("RES T2: {} {}", reply.status, reply.body.chars().take(300).collect::<String>());
        assert_eq!(reply.status, 200, "{}", reply.body);
        let again = ask(&prompt, 8);
        assert_eq!(again.json()["choices"][0]["text"], reply.json()["choices"][0]["text"]);
    }
}
