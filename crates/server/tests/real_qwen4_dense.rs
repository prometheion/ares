//! The `ares` binary serving a dense Qwen4 (Q8 of `docs/dev/architecture/pipelines.md`): a
//! made-up `qwen4exp` file without experts (T1 at the kernels' sizes,
//! `ares_model::qwen4exp::synthetic::Shape::small_dense_kernels`) goes to the dense pipeline's
//! load, which says so in its log with its streams and its indexer's dense limit, and answers,
//! also a prompt past that limit (its rows read the cells the indexer selects). How close its logits are to the CPU reference is judged in
//! `ares-model` (`tests/qwen4_dense.rs`); its weights are made up, so its text is not.
//!
//! Needs `ARES_TEST_CUDA=1`; `ARES_TEST_DEVICE` names the device (default 0), `ARES_TEST_PORT`
//! the first of the ports on 127.0.0.1 the tests listen on (default 18991).
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-server --test real_qwen4_dense -- --nocapture
//! ```

use std::path::PathBuf;
use std::time::Duration;

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::qwen4exp::synthetic::{Shape, Synthetic};
use common::process::serve_model;
use serde_json::json;

mod common;

#[test]
fn a_dense_qwen4_loads_on_the_dense_pipeline_and_answers_within_its_dense_limit() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run this test");
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("real-qwen4-dense");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t1-kernels.gguf");
    // A vocabulary of the 256 bytes (GPT-2's byte-level alphabet) and a few more, through
    // Qwen4's pre-tokenizer, which the server's tokenizer needs; the made-up model's own is no
    // byte-level one.
    let shape = Shape { n_vocab: 288, ..Shape::small_dense_kernels() };
    let model = Synthetic { shape, ..Synthetic::small(7) };
    std::fs::write(&path, model.bytes_merged(None, true)).unwrap();
    let made = Gguf::open(&path).unwrap();
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|byte| {
            let printable = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
            let moved = (0..byte).filter(|&b| !printable(b)).count() as u32;
            let at = if printable(byte) { u32::from(byte) } else { 0x100 + moved };
            char::from_u32(at).unwrap().to_string()
        })
        .collect();
    // The rest are control tokens (type 3), which no text makes.
    tokens.extend((256..288).map(|i| format!("<made {i}>")));
    let types: Vec<i32> = (0..288).map(|i| if i < 256 { 1 } else { 3 }).collect();
    let mut file = GgufBuilder::new();
    let replaced = ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.pre"];
    for (key, ty, bytes) in made.raw_metadata() {
        if !replaced.contains(&key) {
            file = file.raw(key, ty, bytes);
        }
    }
    file = file
        .str("tokenizer.ggml.pre", "qwen4")
        .str_array("tokenizer.ggml.tokens", &tokens)
        .i32_array("tokenizer.ggml.token_type", &types);
    for t in made.tensors() {
        file = file.tensor(&t.name, t.dims.as_slice(), t.ty, made.data(t).to_vec());
    }
    let bytes = file.build();
    drop(made);
    std::fs::write(&path, bytes).unwrap();
    let device = std::env::var("ARES_TEST_DEVICE").unwrap_or_else(|_| "0".to_owned());
    let port = common::process::port(18991, 0);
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
