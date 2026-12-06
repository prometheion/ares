//! The `ares` binary serving Qwen4-35B-A3B over real sockets: it answers in German and in
//! English on two devices in both placements and on one, it thinks and hands the thinking apart,
//! and it drafts with the MTP block its file carries. How close its answers are to the CPU
//! reference is judged in `ares-model` (`qwen4exp_runtime`, `qwen4exp_35b`).
//!
//! Needs `ARES_TEST_CUDA=1` and `ARES_TEST_QWEN4_35B` (the first part of its split file); the
//! placements of two devices need two (`ARES_TEST_DEVICES`, default `0,1`).
//! `ARES_TEST_QWEN4_RAM` is the RAM limit of its servers (default `8G`), `ARES_TEST_PORT` the
//! first of the ports on 127.0.0.1 the tests listen on (default 18971). A server loads in about
//! 20 seconds; the first load with its MTP block writes the block smaller and measures it, about
//! two minutes.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_QWEN4_35B=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
//!     cargo test --release -p ares-server --test real_qwen4 -- --test-threads=1 --nocapture
//! ```

use std::path::PathBuf;
use std::time::Duration;

use common::model_file;
use common::process::{Client, ENGLISH, GERMAN, serve_model};
use common::socket::Reply;
use serde_json::json;

mod common;

fn port(offset: u16) -> u16 {
    common::process::port(18971, offset)
}

/// How long a load may take: the first with the MTP block loads it four times.
const SLOW: Duration = Duration::from_secs(600);

fn model() -> Option<PathBuf> {
    model_file("ARES_TEST_QWEN4_35B", "the first part of Qwen4-35B-A3B")
}

fn ram() -> String {
    std::env::var("ARES_TEST_QWEN4_RAM").unwrap_or_else(|_| "8G".to_owned())
}

fn answer(reply: &Reply) -> String {
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()["choices"][0]["message"]["content"].as_str().expect("a text").to_owned()
}

fn mentions(text: &str, words: &[&str]) -> bool {
    let text = text.to_lowercase();
    words.iter().any(|w| text.contains(w))
}

const HASH_TABLE: &str = "Explain in three sentences how a hash table works.";
/// How every answer to [`HASH_TABLE`] begins: the CPU reference's greedy answer goes on "uses a
/// hash function to convert a key into a specific index" (`qwen4exp_35b` in `ares-model`), and so
/// did the tensor split's on the RTX 4070 and RTX 3060; the split by layers went on "is a data
/// structure", as llama.cpp's build of ggml-org/llama.cpp#33626 does on the CPU. The fourth token
/// is a near tie (" uses" -0.73 and " is" -1.23 in the reference's log-probabilities).
const HASH_TABLE_START: &str = "A hash table ";
const GERMAN_WORDS: &[&str] = &["licht", "streu", "rayleigh", "wellenl", "atmosph"];
const ENGLISH_WORDS: &[&str] = &["light", "scatter", "rayleigh", "wavelength", "atmosphere"];

/// Two devices in both placements and the first device alone: answers in German and in
/// English, the reference's beginning, thinking handed apart from the answer, and every pick
/// of an expert a hit or a miss.
#[test]
fn qwen4_35b_answers_in_every_placement() {
    let Some(model) = model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let first = devices.split(',').next().unwrap_or("0").to_owned();
    let mut placements = vec![(2, first.clone(), None)];
    if devices.contains(',') {
        placements
            .splice(0..0, [(0, devices.clone(), Some("tensor")), (1, devices, Some("layer"))]);
    }
    let ram = ram();
    for (offset, devices, split) in placements {
        let what = format!("devices {devices}, {}", split.unwrap_or("one"));
        let mut flags = vec!["--devices", &devices, "--ram", &ram, "--drafters", "none"];
        flags.extend(split.map(|split| ["--split", split]).into_iter().flatten());
        flags.extend(["--chat-var", "enable_thinking=false"]);
        let mut server = serve_model(&model, port(offset), &flags, SLOW);
        let log = server.logged().join("\n");
        assert!(log.contains("40 layers of width 2048"), "{what}: {log}");
        assert!(log.contains("plan: RAM"), "{what}: the plan says where the RAM goes");
        let client: &Client = &server;
        let ask = |question: &str| {
            let body = client.chat(question, json!({"max_tokens": 80, "temperature": 0}));
            client.post("/v1/chat/completions", &body)
        };
        let text = answer(&ask(GERMAN));
        eprintln!("RES {what}: German answer {text:?}");
        assert!(mentions(&text, GERMAN_WORDS), "{what}: {text:?}");
        let text = answer(&ask(ENGLISH));
        eprintln!("RES {what}: English answer {text:?}");
        assert!(mentions(&text, ENGLISH_WORDS), "{what}: {text:?}");
        let text = answer(&ask(HASH_TABLE));
        assert!(text.starts_with(HASH_TABLE_START), "{what}: {text:?}");
        assert!(mentions(&text, &["hash function"]), "{what}: {text:?}");

        // Thinking, which the model closes with `</think>` and no white space: the reasoning
        // apart from the content, neither with the tags.
        let body = client.chat(
            "What is 17 * 23? Answer briefly.",
            json!({
                "max_tokens": 300,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": true},
            }),
        );
        let reply = client.post("/v1/chat/completions", &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let message = &reply.json()["choices"][0]["message"];
        let reasoning = message["reasoning_content"].as_str().unwrap_or("");
        let content = message["content"].as_str().unwrap_or("");
        eprintln!("RES {what}: reasoning {reasoning:?}, content {content:?}");
        assert!(reasoning.contains("391") && content.contains("391"), "{what}: {message}");
        assert!(!reasoning.contains("think>") && !content.contains("think>"), "{what}");

        let (picks, hits) =
            (client.metric("expert_picks_total"), client.metric("expert_hits_total"));
        let misses = client.metric("expert_misses_ram_total")
            + client.metric("expert_misses_disk_total")
            + client.metric("expert_misses_on_their_way_total");
        assert!(picks > 1000 && hits > 0, "{what}: {picks} picks, {hits} hits");
        assert_eq!(picks, hits + misses, "{what}: every pick was a hit or a miss");
        server.stop();
    }
}

/// How far below the most likely token, in the log-probabilities of the reply without drafts, the
/// token of the reply with drafts may be where the two part: a near tie that the rounding of other
/// steps flips (`NEAR_TIE_NATS` of `qwen4exp_runtime`). With the CPU serving misses two runs
/// differ at near ties without any draft, so the replies are compared up to where they part.
const NEAR_TIE_NATS: f64 = 0.25;

/// The token ids of a reply that reported its probabilities, with them.
fn tokens(reply: &Reply) -> Vec<serde_json::Value> {
    assert_eq!(reply.status, 200, "{}", reply.body);
    let tokens = reply.json()["choices"][0]["logprobs"]["content"].as_array().cloned();
    tokens.expect("the reply reports its tokens")
}

/// The MTP block the file carries (`--drafters mtp`): the plan names it, drafts are verified
/// and some accepted, and the greedy reply with drafts is the one without, token for token, up to
/// where a near tie parts them: there the reply without drafts has the token of the reply with
/// drafts at most [`NEAR_TIE_NATS`] below its own.
#[test]
fn qwen4_35b_drafts_with_the_block_its_file_carries() {
    let Some(model) = model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = ram();
    let flags = [
        "--devices",
        &devices,
        "--ram",
        &ram,
        "--chat-var",
        "enable_thinking=false",
        "--drafters",
        "mtp",
    ];
    let mut server = serve_model(&model, port(3), &flags, SLOW);
    let log = server.logged().join("\n");
    assert!(log.contains("the model's MTP block"), "the plan names it: {log}");
    let client: &Client = &server;
    let ask = |question: &str, draft: bool| {
        let body = client.chat(
            question,
            json!({"max_tokens": 80, "temperature": 0, "draft": draft, "logprobs": true,
                   "top_logprobs": 8}),
        );
        client.post("/v1/chat/completions", &body)
    };
    let reply = ask(HASH_TABLE, true);
    let drafted = answer(&reply);
    let drafted_tokens = tokens(&reply);
    eprintln!("RES drafts: {drafted:?}");
    // A reply that reports its probabilities is drafted for all the same.
    assert!(client.metric("drafts_proposed_total") > 0, "the reply with drafts had none");
    assert!(drafted.starts_with(HASH_TABLE_START), "{drafted:?}");
    let text = answer(&ask(GERMAN, true));
    assert!(mentions(&text, GERMAN_WORDS), "{text:?}");
    let (proposed, accepted) =
        (client.metric("drafts_proposed_total"), client.metric("drafts_accepted_total"));
    eprintln!("RES drafts: {proposed} verified, {accepted} accepted");
    assert!(proposed > 0 && accepted > 0 && accepted <= proposed, "{proposed}, {accepted}");
    let reply = ask(HASH_TABLE, false);
    let plain = answer(&reply);
    let plain_tokens = tokens(&reply);
    assert_eq!(client.metric("drafts_proposed_total"), proposed, "a request without drafts");
    eprintln!("RES without drafts: {plain:?}");
    let id = |token: &serde_json::Value| token["id"].as_u64().expect("a token id");
    let parted = drafted_tokens.iter().zip(&plain_tokens).position(|(a, b)| id(a) != id(b));
    match parted {
        None => {
            assert_eq!(drafted_tokens.len(), plain_tokens.len(), "drafts changed the length");
            assert_eq!(drafted, plain);
            eprintln!("RES with and without drafts: the same {} tokens", plain_tokens.len());
        }
        Some(at) => {
            let (token, there) = (id(&drafted_tokens[at]), &plain_tokens[at]);
            let best = there["logprob"].as_f64().expect("a log-probability");
            let alternatives = there["top_logprobs"].as_array().expect("the alternatives");
            let its =
                alternatives.iter().find(|a| id(a) == token).and_then(|a| a["logprob"].as_f64());
            let behind = its.map_or(f64::INFINITY, |its| best - its);
            eprintln!(
                "RES with drafts the reply parts at token {at} of {}: {token} and not {}, {behind:.3} \
                 below it without drafts",
                plain_tokens.len(),
                id(there)
            );
            assert!(
                behind <= NEAR_TIE_NATS,
                "drafts changed the reply at token {at}: {token}, {behind:.3} below the token \
                 without drafts ({drafted:?} against {plain:?})"
            );
        }
    }
    server.stop();
}
