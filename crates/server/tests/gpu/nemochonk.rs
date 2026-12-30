//! The `ares` binary and a made-up Mistral 5 Nano (`nemochonk::synthetic`, at sizes the kernels
//! take): a mixture whose layers have three updates of a recurrent state, attention without a
//! rotation, streams that constants mix, and experts, a dense part or nothing behind the mixer. The
//! file holds the MTP block of the model behind the layers.
//!
//! The server loads it as any other mixture, on one device and split by layers, and answers prompts
//! that are new, that come from the prompt cache, and two at once: each first token is held to the
//! reference's logits. Without drafts (`--drafters none`) the load leaves the block alone; with
//! them, from the model's file or from one of its own, the block drafts and the answers are the
//! same.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_VULKAN=1 cargo test -p ares-server --test gpu nemochonk -- --test-threads=1
//! ```

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::common::process::{Client, port, serve_model};
use ares_gguf::Gguf;
use ares_model::nemochonk::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_model::synthetic::nemochonk::{Holds, Shape, Synthetic, Types};
use serde_json::{Value, json};

/// How long the load of the model and an answer of it may take.
const LIMIT: Duration = Duration::from_secs(300);

/// The tokens of a prompt: past the 32 cells a row of attention reads, and past the first
/// checkpoint of the prompt cache.
const PROMPT: usize = 700;

/// How far behind the reference's best token a first token may be, in parts of the logits' RMS
/// (`ares_model::synthetic::cases::PICKS_WITHIN`, for the same model).
const BEHIND: f64 = 0.13;

fn made_up() -> Synthetic {
    let shape = Shape { byte_vocab: true, ..Shape::kernels() };
    Synthetic { shape, seed: 8, types: Types::FloatsAndExperts }
}

/// A prompt of letters, each a token of its own whose id is its byte; another for each `seed`.
fn prompt(seed: u64) -> String {
    let tokens = made_up().shape.tokens(PROMPT, seed);
    tokens.into_iter().map(|token| char::from(b'a' + (token % 26) as u8)).collect()
}

/// The reference's logits behind each of `prompts`.
fn reference(path: &Path, prompts: &[String]) -> Vec<Vec<f32>> {
    let gguf = Gguf::open(path).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let behind = |prompt: &String| {
        let tokens: Vec<u32> = prompt.bytes().map(u32::from).collect();
        let mut state = SequenceState::new(&config);
        reference.forward(&mut state, &tokens, LogitRows::Last).unwrap().logits
    };
    prompts.iter().map(behind).collect()
}

/// How far `token` is behind the best of `logits`, in parts of their RMS.
fn behind(logits: &[f32], token: usize) -> f64 {
    let best = logits.iter().copied().fold(f32::MIN, f32::max);
    let squares: f64 = logits.iter().map(|v| f64::from(*v).powi(2)).sum();
    f64::from(best - logits[token]) / (squares / logits.len() as f64).sqrt()
}

/// The answer to `prompt`: its first token, and how many tokens of the prompt the cache held.
fn ask(server: &Client, prompt: &str) -> (usize, u64) {
    let body = json!({ "prompt": prompt, "max_tokens": 8, "temperature": 0, "n_probs": 1 });
    let reply = server.post("/v1/completions", &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let reply: Value = reply.json();
    let first = &reply["choices"][0]["logprobs"]["content"][0]["id"];
    assert_eq!(reply["usage"]["prompt_tokens"], PROMPT, "a letter is a token: {reply}");
    let cached = &reply["usage"]["prompt_tokens_details"]["cached_tokens"];
    let first = first.as_u64().unwrap_or_else(|| panic!("a token's id: {reply}"));
    (first as usize, cached.as_u64().unwrap_or(0))
}

/// Serves the model with `flags` and asks it. It drafts with its MTP block or with nothing, as
/// `--drafters` among them says.
fn answers(path: &Path, port: u16, flags: &[&str], prompts: &[String], want: &[Vec<f32>]) {
    let mut all = vec!["--context", "4096", "--parallel", "2", "--ram", "4G"];
    all.extend(flags);
    let mut server = serve_model(path, port, &all, LIMIT);
    let held = |(token, cached): (usize, u64), at: usize, what: &str| {
        let off = behind(&want[at], token);
        eprintln!("RES {flags:?}, {what}: {off:.3} of the RMS behind, {cached} tokens cached");
        assert!(off < BEHIND, "{flags:?}, {what}: token {token} is {off:.3} behind");
        cached
    };
    // A prompt that is new, and the same from the prompt cache.
    assert_eq!(held(ask(&server, &prompts[0]), 0, "a new prompt"), 0);
    let cached = held(ask(&server, &prompts[0]), 0, "the same again");
    assert!(cached >= PROMPT as u64 / 2, "{flags:?}: {cached} tokens from the cache");
    // Two at once, neither of which it has seen.
    let client: &Client = &server;
    let both = std::thread::scope(|scope| {
        [1, 2].map(|at| scope.spawn(move || ask(client, &prompts[at]))).map(|asked| asked.join())
    });
    for (at, answer) in (1..).zip(both) {
        held(answer.expect("an answer"), at, "one of two at once");
    }
    let log = server.logged().join("\n");
    let drafts = !flags.contains(&"none");
    assert_eq!(log.contains("MTP block, on device"), drafts, "{flags:?}: {log}");
    server.stop();
}

/// The model, its prompts and the reference's logits behind them.
fn model() -> (PathBuf, Vec<String>, Vec<Vec<f32>>) {
    let path = crate::common::scratch("nemochonk-served").join("made.gguf");
    made_up().write(&path, Holds::ModelAndBlock).unwrap();
    let prompts: Vec<_> = (1..=3).map(prompt).collect();
    let want = reference(&path, &prompts);
    (path, prompts, want)
}

/// The file of the model's block alone, beside the model's.
fn block(model: &Path) -> String {
    let path = model.with_file_name("block.gguf");
    made_up().write(&path, Holds::Block).unwrap();
    path.to_str().unwrap().to_owned()
}

#[test]
fn a_made_up_mistral_5_nano_answers_on_cuda() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open CUDA devices");
        return;
    }
    let (path, prompts, want) = model();
    let device = crate::common::test_device().to_string();
    let one = ["--devices", &device, "--drafters"];
    let block = block(&path);
    answers(&path, port(18700, 0), &[&one[..], &["none"]].concat(), &prompts, &want);
    answers(&path, port(18700, 4), &[&one[..], &["mtp"]].concat(), &prompts, &want);
    answers(&path, port(18700, 5), &[&one[..], &[&block]].concat(), &prompts, &want);
    if ares_cuda::devices().map_or(0, |devices| devices.len()) > 1 {
        // The default over two devices, and the split asked for.
        let two = ["--devices", "0,1", "--drafters"];
        answers(&path, port(18700, 1), &[&two[..], &["none"]].concat(), &prompts, &want);
        let split = ["mtp", "--split", "layer", "--shares", "0.5,0.5"];
        answers(&path, port(18700, 2), &[&two[..], &split].concat(), &prompts, &want);
    }
}

#[test]
fn a_made_up_mistral_5_nano_answers_on_vulkan() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
        return;
    }
    let (path, prompts, want) = model();
    let device = crate::common::test_device().to_string();
    let backend = ["--backend", "vulkan", "--devices", &device, "--drafters"];
    answers(&path, port(18700, 3), &[&backend[..], &["none"]].concat(), &prompts, &want);
    answers(&path, port(18700, 6), &[&backend[..], &["mtp"]].concat(), &prompts, &want);
}
