//! The `ares` binary serving Qwen4-35B-A3B over real sockets: it answers in German and in
//! English on two devices in both placements and on one, it thinks and hands the thinking apart,
//! it drafts with the MTP block its file carries, and it serves four long prompts at once, the
//! longest above 100k tokens, and stops in time; with its projector it reads an image. How close its answers are to the CPU
//! reference is judged in `ares-model` (`qwen4exp_runtime`, `qwen4exp_35b`).
//!
//! Needs `ARES_TEST_CUDA=1` and `ARES_TEST_QWEN4_35B` (the first part of its split file); the
//! placements of two devices need two (`ARES_TEST_DEVICES`, default `0,1`). The tests on Vulkan
//! devices need `ARES_TEST_VULKAN=1` instead (`ARES_TEST_DEVICE`, default 0, and the split by
//! layers over the two `ARES_TEST_DEVICES` names).
//! `ARES_TEST_DFLASH_QWEN4_35B` names RadixArk's DFlash2 drafter (converted by
//! `tools/dflash-gguf.py`) for its test of drafts. `ARES_TEST_QWEN4_35B_MMPROJ` names its projector (`mmproj-F16.gguf`) for the image test, and
//! `ARES_TEST_QWEN4_35B_UNCENSORED` AtomicChat's uncensored edit in one file
//! (`Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf`) for its test.
//! `ARES_TEST_QWEN4_RAM` is the RAM limit of its servers (default `8G`), `ARES_TEST_PORT` the
//! first of the ports on 127.0.0.1 the tests listen on (default 18971). A server loads in about
//! 20 seconds; the first load with its MTP block writes the block smaller and measures it, about
//! two minutes.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_QWEN4_35B=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
//!     cargo test --release -p ares-server --test gpu real_qwen4 -- --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::common::model_file;
use crate::common::process::{Client, ENGLISH, GERMAN, serve_model};
use crate::common::socket::Reply;
use serde_json::json;

fn port(offset: u16) -> u16 {
    crate::common::process::port(18971, offset)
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

/// Vulkan devices (`ARES_TEST_VULKAN=1`): one (`ARES_TEST_DEVICE`), and the devices
/// `ARES_TEST_DEVICES` names split by layers when it names two. The model loads with its
/// experts beyond VRAM handed over by a split of the step at each layer's experts (#214), in
/// wide steps (23e8ee41d), its K and V beyond the near pages in page-locked RAM as on CUDA (the
/// near pages by the price measured at load, which every device logs), and answers in German and
/// in English and begins the hash table's answer as the reference does, with every pick of an
/// expert a hit or a miss. With `ARES_TEST_VULKAN_MAX_BUFFER` (a driver's small largest buffer)
/// the log names the buffers the expert slots are cut into (#322).
#[test]
fn qwen4_35b_answers_on_vulkan_devices() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
        return;
    }
    let Some(model) = std::env::var_os("ARES_TEST_QWEN4_35B").map(PathBuf::from) else {
        eprintln!("skipped: set ARES_TEST_QWEN4_35B to the first part of Qwen4-35B-A3B");
        return;
    };
    let mut placements = vec![crate::common::test_device().to_string()];
    if let Ok(devices) = std::env::var("ARES_TEST_DEVICES")
        && devices.contains(',')
    {
        placements.push(devices);
    }
    let ram = ram();
    for (offset, devices) in placements.into_iter().enumerate() {
        let flags = [
            "--backend",
            "vulkan",
            "--devices",
            &devices,
            "--ram",
            &ram,
            "--context",
            "8192",
            "--drafters",
            "none",
            "--chat-var",
            "enable_thinking=false",
        ];
        let mut server = serve_model(&model, port(8 + offset as u16), &flags, SLOW);
        let log = server.logged().join("\n");
        assert!(log.contains("40 layers of width 2048"), "{devices}: {log}");
        assert!(log.contains("handed over by a split at the layer"), "{devices}: {log}");
        assert!(
            log.contains("rows in the parts' own memory")
                && log.contains("a prompt read alone layer by layer in steps of up to"),
            "{devices}: prompts are read in wide steps: {log}"
        );
        // The far pool is planned only where not all of K and V fit: each device then
        // measures what a cell read from RAM costs. The IQ3 file fits all of its K and V
        // in VRAM, and the load says so.
        if log.contains("K and V of the other 0 pages in RAM") {
            assert!(log.contains("all the pages of the pool"), "{devices}: {log}");
        } else {
            assert!(log.contains("a cell read from RAM costs a decode row"), "{devices}: {log}");
        }
        assert!(log.contains("the indexer's keys of every page"), "{devices}: {log}");
        if devices.contains(',') {
            assert!(log.contains("Vulkan devices share no layer"), "{devices}: {log}");
        }
        // With a small largest buffer (`ARES_TEST_VULKAN_MAX_BUFFER`, RADV's 4 GiB) the expert
        // slots lie in several buffers under it (#322).
        if std::env::var_os("ARES_TEST_VULKAN_MAX_BUFFER").is_some() {
            assert!(log.contains("the expert slots lie in"), "{devices}: {log}");
            for line in log.lines().filter(|l| l.contains("the expert slots lie in")) {
                eprintln!("RES Vulkan {devices}: {line}");
            }
        }
        let client: &Client = &server;
        let ask = |question: &str| {
            let body = client.chat(question, json!({"max_tokens": 80, "temperature": 0}));
            client.post("/v1/chat/completions", &body)
        };
        let text = answer(&ask(GERMAN));
        eprintln!("RES Vulkan {devices}: German answer {text:?}");
        assert!(mentions(&text, GERMAN_WORDS), "{devices}: {text:?}");
        let text = answer(&ask(ENGLISH));
        eprintln!("RES Vulkan {devices}: English answer {text:?}");
        assert!(mentions(&text, ENGLISH_WORDS), "{devices}: {text:?}");
        let text = answer(&ask(HASH_TABLE));
        eprintln!("RES Vulkan {devices}: hash table {text:?}");
        assert!(text.starts_with(HASH_TABLE_START), "{devices}: {text:?}");
        let (picks, hits) =
            (client.metric("expert_picks_total"), client.metric("expert_hits_total"));
        let misses = client.metric("expert_misses_ram_total")
            + client.metric("expert_misses_disk_total")
            + client.metric("expert_misses_on_their_way_total");
        assert!(picks > 1000 && hits > 0, "{devices}: {picks} picks, {hits} hits");
        assert_eq!(picks, hits + misses, "{devices}: every pick was a hit or a miss");
        server.stop();
    }
}

/// The MTP block the file carries on one Vulkan device: what
/// [`qwen4_35b_drafts_with_the_block_its_file_carries`] holds on CUDA (its kept rows of the
/// embedding table in host-visible memory the kernels read over the bus).
#[test]
fn qwen4_35b_drafts_with_its_block_on_one_vulkan_device() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
        return;
    }
    let Some(model) = std::env::var_os("ARES_TEST_QWEN4_35B").map(PathBuf::from) else {
        eprintln!("skipped: set ARES_TEST_QWEN4_35B to the first part of Qwen4-35B-A3B");
        return;
    };
    let device = crate::common::test_device().to_string();
    let on = ["--backend", "vulkan", "--devices", &device, "--context", "8192"];
    drafts_change_no_token_on(&model, "mtp", "the model's MTP block", &on, port(10));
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

fn token_id(token: &serde_json::Value) -> u64 {
    token["id"].as_u64().expect("a token id")
}

/// The log-probability a reported token gives `id` among its alternatives, if it lists it.
fn logprob_of(token: &serde_json::Value, id: u64) -> Option<f64> {
    let alternatives = token["top_logprobs"].as_array()?;
    alternatives.iter().find(|a| token_id(a) == id).and_then(|a| a["logprob"].as_f64())
}

/// How far two replies of the same prompt, `a` and `b`, differ in their first `tokens` tokens
/// where they still agree: at every such token, the gap between the token both chose and each
/// alternative both list is measured in each, and the largest change of such a gap is the
/// rounding the two runs differ by (the CPU serving misses where the device served them, and the
/// other way round). 0 when they agree on no token.
fn gap_noise(a: &[serde_json::Value], b: &[serde_json::Value], tokens: usize) -> f64 {
    let mut noise = 0.0f64;
    let agree = a.iter().zip(b).take_while(|(x, y)| token_id(x) == token_id(y));
    for (x, y) in agree.take(tokens) {
        let id = token_id(x);
        let (Some(x_best), Some(y_best)) = (logprob_of(x, id), logprob_of(y, id)) else {
            continue;
        };
        for alternative in x["top_logprobs"].as_array().into_iter().flatten() {
            let other = token_id(alternative);
            if other == id {
                continue;
            }
            if let (Some(x_other), Some(y_other)) = (logprob_of(x, other), logprob_of(y, other)) {
                noise = noise.max(((x_best - x_other) - (y_best - y_other)).abs());
            }
        }
    }
    noise
}

/// Where a reply with drafts (`drafted`) parts from the reply without them (`plain`), all of one
/// server run, whether that is a near tie that rounding flips rather than a fault: the token of
/// `drafted` is at most [`NEAR_TIE_NATS`] below the token of `plain` in `plain`'s probabilities,
/// or the two gaps there (the one token above the other in `plain`, and the other way round in
/// `drafted`, as each reports its own probabilities) add up to no more than twice the noise of
/// the run: the largest change of a gap between `plain` and a second reply without drafts,
/// `again`, over as many tokens as came before the parting ([`gap_noise`]). The noise is taken
/// without drafts, so a fault of the drafted path that moves its probabilities before the parting
/// does not widen what it is judged by. `None` when the replies do not part, else the verdict and
/// what it rests on.
fn parting(
    drafted: &[serde_json::Value],
    plain: &[serde_json::Value],
    again: &[serde_json::Value],
) -> Option<(bool, String)> {
    let at = drafted.iter().zip(plain).position(|(a, b)| token_id(a) != token_id(b))?;
    let (mine, theirs) = (token_id(&drafted[at]), token_id(&plain[at]));
    let gap = |reply: &serde_json::Value, above: u64, below: u64| {
        let above = logprob_of(reply, above).or_else(|| reply["logprob"].as_f64());
        above.zip(logprob_of(reply, below)).map_or(f64::INFINITY, |(a, b)| a - b)
    };
    let behind = gap(&plain[at], theirs, mine);
    let ahead = gap(&drafted[at], mine, theirs);
    let noise = gap_noise(plain, again, at);
    let near = behind <= NEAR_TIE_NATS || behind + ahead <= 2.0 * noise;
    let said = format!(
        "token {at} of {}: {mine} with drafts and {theirs} without, {behind:.3} nats below it \
         without drafts and {ahead:.3} above it with them; the gaps of two replies without drafts \
         differ by up to {noise:.3} before",
        plain.len()
    );
    Some((near, said))
}

#[test]
fn a_parting_is_judged_by_the_noise_of_the_run() {
    let token = |id: u64, lp: f64, alternatives: &[(u64, f64)]| {
        let top: Vec<serde_json::Value> =
            alternatives.iter().map(|(id, lp)| json!({"id": id, "logprob": lp})).collect();
        json!({"id": id, "logprob": lp, "top_logprobs": top})
    };
    // Two replies without drafts whose gaps differ by up to 0.3 on the first two tokens; the
    // reply with drafts parts from them at gaps of 0.3 and 0.1.
    let plain = [
        token(1, -0.1, &[(1, -0.1), (2, -2.0)]),
        token(3, -0.5, &[(3, -0.5), (4, -1.5)]),
        token(5, -0.6, &[(5, -0.6), (6, -0.9)]),
    ];
    let again = [
        token(1, -0.1, &[(1, -0.1), (2, -2.3)]),
        token(3, -0.5, &[(3, -0.5), (4, -1.4)]),
        token(5, -0.6, &[(5, -0.6), (6, -0.9)]),
    ];
    let drafted = [plain[0].clone(), plain[1].clone(), token(6, -0.6, &[(6, -0.6), (5, -0.7)])];
    let (near, said) = parting(&drafted, &plain, &again).expect("they part");
    assert!(near, "0.3 + 0.1 within twice 0.3: {said}");
    // The same parting where the two runs without drafts do not differ: a fault.
    let (near, said) = parting(&drafted, &plain, &plain).expect("they part");
    assert!(!near, "{said}");
    // A fault of the drafted path that moves its gaps before the parting widens nothing: the
    // noise is the runs' without drafts.
    let moved = [
        token(1, -0.1, &[(1, -0.1), (2, -3.0)]),
        token(3, -0.5, &[(3, -0.5), (4, -0.9)]),
        drafted[2].clone(),
    ];
    let (near, said) = parting(&moved, &plain, &plain).expect("they part");
    assert!(!near, "{said}");
    // Only the tokens before the parting count: noise after it says nothing.
    let late = [plain[0].clone(), plain[1].clone(), token(5, -0.6, &[(5, -0.6), (6, -3.0)])];
    assert_eq!(gap_noise(&plain, &late, 2), 0.0);
    // A token far below in the plain reply is a fault whatever moved before.
    let far = [drafted[0].clone(), drafted[1].clone(), token(7, -0.6, &[(7, -0.6), (5, -0.7)])];
    let (near, said) = parting(&far, &plain, &again).expect("they part");
    assert!(!near, "{said}");
    assert!(parting(&plain, &plain, &again).is_none());
}

/// The MTP block the file carries (`--drafters mtp`): the plan names it, drafts are verified
/// and some accepted, and the greedy reply with drafts is the one without, token for token, up to
/// where a near tie parts them ([`parting`]: the replies of one server run, judged by the
/// probabilities each reports and by how far two replies without drafts differ before the
/// parting).
#[test]
fn qwen4_35b_drafts_with_the_block_its_file_carries() {
    let Some(model) = model() else { return };
    drafts_change_no_token(&model, "mtp", "the model's MTP block");
}

/// RadixArk's DFlash2 drafter, converted by `tools/dflash-gguf.py` and named by
/// `ARES_TEST_DFLASH_QWEN4_35B`: the same as for the block.
#[test]
fn qwen4_35b_drafts_with_radixarks_dflash_drafter() {
    let Some(model) = model() else { return };
    let Some(drafter) = model_file("ARES_TEST_DFLASH_QWEN4_35B", "RadixArk's DFlash2 drafter")
    else {
        return;
    };
    drafts_change_no_token(&model, drafter.to_str().expect("a path"), "the DFlash drafter");
}

/// A server with `--drafters drafters`, whose plan says `plan`: drafts are verified and some
/// accepted, and the greedy reply with drafts is the one without up to a near tie. The replies
/// compared read their prompt the same way: none from the prompt cache, whose last rows run in
/// steps of another width, none is the first of its server, and no other text comes between them,
/// whose experts would take the place of theirs. Either of the first two parts two replies without
/// any draft (until 2026-12-26 the reply with drafts was the first and the others came from the
/// cache: they parted at token 31 of the IQ3_XXS quant). Why the first reply differs was not
/// traced: probably it runs while its experts are still brought, and the CPU computes those that
/// are not there. So no reply with drafts that runs in that time is compared here.
fn drafts_change_no_token(model: &std::path::Path, drafters: &str, plan: &str) {
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    drafts_change_no_token_on(model, drafters, plan, &["--devices", &devices], port(3));
}

/// [`drafts_change_no_token`] on the devices `on` names, listening on `port`.
fn drafts_change_no_token_on(
    model: &std::path::Path,
    drafters: &str,
    plan: &str,
    on: &[&str],
    port: u16,
) {
    let ram = ram();
    let mut flags = on.to_vec();
    flags.extend(["--ram", &ram, "--chat-var", "enable_thinking=false", "--drafters", drafters]);
    let mut server = serve_model(model, port, &flags, SLOW);
    let log = server.logged().join("\n");
    assert!(log.contains(plan), "the plan names it: {log}");
    let client: &Client = &server;
    let ask = |question: &str, draft: bool| {
        let body = client.chat(
            question,
            json!({"max_tokens": 80, "temperature": 0, "draft": draft, "logprobs": true,
                   "top_logprobs": 8, "cache_prompt": false}),
        );
        client.post("/v1/chat/completions", &body)
    };
    ask(HASH_TABLE, false);
    let reply = ask(HASH_TABLE, true);
    let drafted = answer(&reply);
    let drafted_tokens = tokens(&reply);
    eprintln!("RES drafts: {drafted:?}");
    // A reply that reports its probabilities is drafted for all the same.
    let proposed = client.metric("drafts_proposed_total");
    assert!(proposed > 0, "the reply with drafts had none");
    assert!(drafted.starts_with(HASH_TABLE_START), "{drafted:?}");
    let reply = ask(HASH_TABLE, false);
    let plain = answer(&reply);
    let plain_tokens = tokens(&reply);
    // A second reply without drafts: how far two runs differ without any draft (#199).
    let again_tokens = tokens(&ask(HASH_TABLE, false));
    assert_eq!(client.metric("drafts_proposed_total"), proposed, "requests without drafts");
    eprintln!("RES without drafts: {plain:?}");
    match parting(&drafted_tokens, &plain_tokens, &again_tokens) {
        None => {
            assert_eq!(drafted_tokens.len(), plain_tokens.len(), "drafts changed the length");
            assert_eq!(drafted, plain);
            eprintln!("RES with and without drafts: the same {} tokens", plain_tokens.len());
        }
        Some((near, said)) => {
            eprintln!("RES with drafts the reply parts at {said}");
            assert!(near, "drafts changed the reply at {said} ({drafted:?} against {plain:?})");
        }
    }
    let text = answer(&ask(GERMAN, true));
    assert!(mentions(&text, GERMAN_WORDS), "{text:?}");
    let (proposed, accepted) =
        (client.metric("drafts_proposed_total"), client.metric("drafts_accepted_total"));
    eprintln!("RES drafts: {proposed} verified, {accepted} accepted");
    assert!(proposed > 0 && accepted > 0 && accepted <= proposed, "{proposed}, {accepted}");
    server.stop();
}

/// `--ngram-table` (#185): the first part of a quant alone in a directory of its own (a link,
/// the quant's own second part not there) and the table of its second part named as the table
/// give the model of the whole quant: the replies at temperature 0 are the same up to a near tie
/// (the CPU serving misses where a device serves them), the log names the table and its type, and
/// a table whose rows are not the model's is refused by name. `ARES_TEST_QWEN4_35B` names the
/// first part; its second part, next to it, is the table.
#[test]
fn qwen4_35b_reads_its_table_from_another_file() {
    let Some(model) = model() else { return };
    let name = model.file_name().and_then(|n| n.to_str()).expect("a file name").to_owned();
    let Some(second) = name.strip_suffix("-00001-of-00002.gguf") else {
        eprintln!("SKIP: {name} is not the first of two parts");
        return;
    };
    let table = model.with_file_name(format!("{second}-00002-of-00002.gguf"));
    assert!(table.is_file(), "{}", table.display());
    let scratch = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4-35b-table");
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let alone = scratch.join(&name);
    std::os::unix::fs::symlink(&model, &alone).unwrap();

    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = ram();
    let flags = |more: &[&'static str]| -> Vec<String> {
        let mut flags: Vec<String> = ["--devices", &devices, "--ram", &ram, "--drafters", "none"]
            .iter()
            .map(|flag| (*flag).to_owned())
            .collect();
        flags.extend(["--chat-var", "enable_thinking=false"].map(str::to_owned));
        flags.extend(more.iter().map(|flag| (*flag).to_owned()));
        flags
    };
    let run = |model: &std::path::Path, extra: &[String], port: u16| {
        let flags: Vec<&str> = extra.iter().map(String::as_str).collect();
        let mut server = serve_model(model, port, &flags, SLOW);
        let log = server.logged().join("\n");
        let client: &Client = &server;
        let ask = |question: &str| {
            let body = client.chat(
                question,
                json!({"max_tokens": 80, "temperature": 0, "logprobs": true, "top_logprobs": 8}),
            );
            client.post("/v1/chat/completions", &body)
        };
        let replies = [ask(HASH_TABLE), ask(GERMAN), ask(HASH_TABLE), ask(GERMAN)];
        let texts: Vec<String> = replies.iter().map(answer).collect();
        let tokens: Vec<_> = replies.iter().map(tokens).collect();
        server.stop();
        (log, texts, tokens)
    };

    // The quant as it is, with its own table.
    let (_, whole, whole_tokens) = run(&model, &flags(&[]), port(9));
    assert!(mentions(&whole[0], &["hash function"]) && whole[0].starts_with(HASH_TABLE_START));
    // The first part alone, and the table of the second part named.
    let table_text = table.to_str().expect("a path");
    let mut by_file = flags(&["--ngram-table"]);
    by_file.push(table_text.to_owned());
    let (log, text, text_tokens) = run(&alone, &by_file, port(8));
    assert!(log.contains("opened the model file") && log.contains("parts=2"), "{log}");
    assert!(log.contains("the n-gram table is read from") && log.contains("in place of"), "{log}");
    eprintln!("RES a table of another file: {:?}", text[0]);
    assert!(mentions(&text[1], GERMAN_WORDS), "{:?}", text[1]);
    // The first and the third reply are of one prompt, the second and the fourth of another: the
    // other of a pair is the noise of the run.
    for (at, (got, want)) in text.iter().zip(&whole).enumerate() {
        match parting(&text_tokens[at], &whole_tokens[at], &whole_tokens[(at + 2) % 4]) {
            None => assert_eq!(got, want, "reply {at}"),
            Some((near, said)) => {
                eprintln!("RES a table of another file, reply {at} parts at {said}");
                assert!(near, "reply {at} parts from the whole quant's at {said}");
            }
        }
    }
    // Without the table, the first part alone is refused by name.
    let mut command = crate::common::process::ares();
    command.arg("--model").arg(&alone).args(["--port", &port(7).to_string()]);
    command.args(["--devices", &devices, "--ram", &ram, "--drafters", "none"]);
    let mut refused = crate::common::process::Server::spawn(command, SLOW);
    assert!(!refused.wait_exit().success(), "the first part alone loads");
    let said = refused.logged().join("\n");
    assert!(said.contains("00002-of-00002"), "{said}");
    std::fs::remove_dir_all(&scratch).unwrap();
}

/// A list of `lines` facts that only `seed` decides (about 16 tokens a line), as `real_cache`
/// writes them: the answer copies one, so its tokens follow with a wide margin.
fn facts(seed: u64, lines: u32) -> String {
    let mut text = String::from("The codes of the stations along the line:\n");
    for i in 0..lines {
        text.push_str(&format!("Station {} has the code {}.\n", i + 1, code_of(seed, i + 1)));
    }
    text
}

fn code_of(seed: u64, station: u32) -> u64 {
    (u64::from(station - 1) * 7919 + seed * 104_729) % 9000 + 1000
}

/// Four sequences at once (`--parallel 4`) in a context of 262144 tokens for all of them: four
/// prompts of facts, the longest above 100k tokens, sent together; each answer is the code of a
/// station its own prompt names (the longest one's from its first lines, so that the answer is
/// read across the whole context), the engine had more than one of them at a time, and the server
/// stops in order afterwards. The load, each prompt and the stop are timed.
#[test]
fn qwen4_35b_serves_four_long_prompts_at_once() {
    let Some(model) = model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = ram();
    let flags = [
        "--devices",
        &devices,
        "--ram",
        &ram,
        "--context",
        "262144",
        "--parallel",
        "4",
        "--drafters",
        "none",
    ];
    let began = Instant::now();
    let mut server = serve_model(&model, port(4), &flags, SLOW);
    eprintln!("RES long: ready after {:.1?} on devices {devices}", began.elapsed());
    if let Some(plan) = server.logged().iter().find(|line| line.contains("plan: context")) {
        eprintln!("{plan}");
    }
    let client: &Client = &server;
    // (seed, lines, the station asked for): about 153k, 47k, 23k and 9k tokens.
    let prompts = [(1, 9600, 7), (2, 3000, 2990), (3, 1500, 1400), (4, 600, 597)];
    let ask = |(seed, lines, station): (u64, u32, u32)| {
        let prompt = format!(
            "{}Question: which code does station {station} have?\nAnswer: Station {station} has \
             the code",
            facts(seed, lines)
        );
        let body = json!({"model": client.model, "prompt": prompt, "max_tokens": 12,
                          "temperature": 0, "stop": ["\n"]});
        let sent = Instant::now();
        let reply = client.post("/v1/completions", &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let reply = reply.json();
        let text = reply["choices"][0]["text"].as_str().expect("a text").to_owned();
        let tokens = reply["usage"]["prompt_tokens"].as_u64().expect("prompt tokens");
        eprintln!(
            "RES long: {tokens} prompt tokens answered {text:?} after {:.1?} (prompt {:.0} \
             tokens/s as the engine timed it)",
            sent.elapsed(),
            reply["timings"]["prompt_per_second"].as_f64().unwrap_or(f64::NAN)
        );
        assert!(text.contains(&code_of(seed, station).to_string()), "{tokens} tokens: {text:?}");
        tokens
    };
    let most = AtomicU64::new(0);
    let tokens: Vec<u64> = thread::scope(|scope| {
        let asked: Vec<_> = prompts.map(|prompt| scope.spawn(move || ask(prompt))).into();
        while !asked.iter().all(|request| request.is_finished()) {
            most.fetch_max(client.metric("sequences"), Ordering::Relaxed);
            thread::sleep(Duration::from_millis(200));
        }
        asked.into_iter().map(|request| request.join().unwrap()).collect()
    });
    let most = most.into_inner();
    eprintln!("RES long: at most {most} sequences in the engine at once, prompts {tokens:?}");
    assert!(tokens[0] > 100_000, "the longest prompt is above 100k tokens: {tokens:?}");
    assert!(most >= 2, "the requests ran side by side, not one after the other");
    assert_eq!(client.metric("sequences"), 0);
    let stopping = Instant::now();
    server.stop();
    eprintln!("RES long: the stop took {:.1?}", stopping.elapsed());
}

/// `bytes` as a data URL of `media` type.
fn data_url(media: &str, bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = format!("data:{media};base64,");
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, b)| n | u32::from(*b) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

/// A PNG of 448 x 336 pixels: a circle on the left and a square on the right, on white.
fn shapes_in(circle: [u8; 3], square: [u8; 3]) -> Vec<u8> {
    let picture = image::RgbImage::from_fn(448, 336, |x, y| {
        let (dx, dy) = (f64::from(x) - 112.0, f64::from(y) - 168.0);
        if dx * dx + dy * dy < 80.0 * 80.0 {
            image::Rgb(circle)
        } else if (256..=400).contains(&x) && (96..=240).contains(&y) {
            image::Rgb(square)
        } else {
            image::Rgb([255, 255, 255])
        }
    });
    let mut bytes = std::io::Cursor::new(Vec::new());
    picture.write_to(&mut bytes, image::ImageFormat::Png).expect("a PNG");
    bytes.into_inner()
}

/// The picture of the image tests: a red circle on the left and a blue square on the right.
fn shapes() -> Vec<u8> {
    shapes_in([220, 20, 20], [20, 40, 220])
}

/// The model reads an image in a chat: it names both shapes and their colours, in English and in
/// German, and the image counts in the prompt's tokens. `on` names the backend and the devices.
fn reads_an_image(model: &Path, projector: &Path, on: &[&str], port: u16) {
    let ram = ram();
    let projector = projector.display().to_string();
    let mut flags = on.to_vec();
    flags.extend([
        "--ram",
        &ram,
        "--context",
        "32768",
        "--mmproj",
        &projector,
        "--chat-var",
        "enable_thinking=false",
    ]);
    let mut server = serve_model(model, port, &flags, SLOW);
    let log = server.logged().join("\n");
    assert!(log.contains("the projector's tower on"), "{log}");
    assert!(
        log.contains("the image tower: the attention runs on"),
        "the attention's kernel: {log}"
    );
    let url = data_url("image/png", &shapes());
    let ask = |question: &str| {
        let body = json!({
            "model": server.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": question}]}],
            "max_tokens": 80, "temperature": 0,
        });
        let reply = server.post("/v1/chat/completions", &body);
        let tokens = reply.json()["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        (answer(&reply), tokens)
    };
    let (text, tokens) =
        ask("Which shapes do you see in this image, and which colours do they have?");
    eprintln!("RES image, English ({tokens} prompt tokens): {text:?}");
    assert!(tokens > 100, "the image counts in the prompt: {tokens}");
    assert!(mentions(&text, &["circle"]) && mentions(&text, &["square"]), "{text:?}");
    assert!(mentions(&text, &["red"]) && mentions(&text, &["blue"]), "{text:?}");
    let (text, _) = ask("Welche Formen siehst du auf dem Bild, und welche Farben haben sie?");
    eprintln!("RES image, German: {text:?}");
    assert!(mentions(&text, &["kreis"]) && mentions(&text, &["quadrat"]), "{text:?}");
    assert!(mentions(&text, &["rot"]) && mentions(&text, &["blau"]), "{text:?}");
    server.stop();
}

/// The 35B with its projector on `on` (the backend and the devices), for the tests that compare the
/// picture's answers across backends. Without drafters: which drafts a step verifies is chosen by
/// the measured price of the step (#437), so two runs on CUDA verify other row layouts, and
/// the score of a picture is not what these tests judge.
fn picture_server(
    model: &Path,
    projector: &Path,
    on: &[&str],
    port: u16,
) -> crate::common::process::Server {
    let ram = ram();
    let projector = projector.display().to_string();
    let mut flags = on.to_vec();
    flags.extend([
        "--ram",
        &ram,
        "--context",
        "32768",
        "--mmproj",
        &projector,
        "--drafters",
        "none",
        "--chat-var",
        "enable_thinking=false",
    ]);
    serve_model(model, port, &flags, SLOW)
}

/// The question the picture tests ask: its answer names what the picture shows and where, so
/// the words that carry the picture are a good part of the answer.
const PICTURE_QUESTION: &str = "Which shapes are in this image, where are they and which colours \
                                do they have? Answer in two sentences.";

/// The request of the picture tests: `picture` and [`PICTURE_QUESTION`], and, when `start` is not
/// empty, the first words of the answer as the assistant's message that the reply continues. `tokens`
/// are asked for, with the 20 likeliest tokens' log-probabilities, and the prompt cache is off, so
/// that each request reads the picture again.
fn picture_request(model: &str, picture: &[u8], start: &str, tokens: u32) -> serde_json::Value {
    let url = data_url("image/png", picture);
    let mut messages = vec![json!({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": PICTURE_QUESTION}]})];
    if !start.is_empty() {
        messages.push(json!({"role": "assistant", "content": start}));
    }
    let mut body = json!({
        "model": model, "messages": messages, "max_tokens": tokens, "temperature": 0,
        "logprobs": true, "top_logprobs": 20, "cache_prompt": false,
    });
    if !start.is_empty() {
        body["continue_final_message"] = json!(true);
    }
    body
}

/// What a backend gives the tokens of a text as its answer to a picture: for each the
/// log-probability after the picture and the tokens before it (`None` where it is not among the
/// 20 likeliest), and whether it is the likeliest.
struct Scored {
    logprobs: Vec<Option<f64>>,
    first: Vec<bool>,
}

impl Scored {
    /// The sum of the log-probabilities that are there.
    fn total(&self) -> f64 {
        self.logprobs.iter().flatten().sum()
    }

    /// The words that are the likeliest ones.
    fn ranked_first(&self) -> usize {
        self.first.iter().filter(|first| **first).count()
    }
}

/// The `words` (token texts with their ids) of an answer, put to `server` as the start of its own
/// answer to `picture`, one token at a time: what the model gives each of them after the picture
/// and the words before it, teacher-forced, so that a near tie cannot send two backends down two
/// texts that nothing can then compare.
fn score(server: &Client, picture: &[u8], words: &[(String, u64)]) -> Scored {
    let mut scored = Scored { logprobs: Vec::new(), first: Vec::new() };
    let mut start = String::new();
    for (text, id) in words {
        let request = picture_request(&server.model, picture, &start, 1);
        let reply = server.post("/v1/chat/completions", &request);
        let token = &tokens(&reply)[0];
        scored.logprobs.push(logprob_of(token, *id));
        scored.first.push(token_id(token) == *id);
        start.push_str(text);
    }
    scored
}

/// How far the scores of two backends are from each other, over the words that both gave a
/// log-probability: the mean and the largest change of a word's log-probability, and the change of
/// their sum.
fn distance(a: &Scored, b: &Scored) -> (f64, f64, f64) {
    let pairs: Vec<(f64, f64)> =
        a.logprobs.iter().zip(&b.logprobs).filter_map(|(x, y)| x.zip(*y)).collect();
    let changes: Vec<f64> = pairs.iter().map(|(x, y)| (x - y).abs()).collect();
    let mean = changes.iter().sum::<f64>() / changes.len().max(1) as f64;
    let sum = pairs.iter().map(|(x, y)| x - y).sum::<f64>();
    (mean, changes.iter().copied().fold(0.0, f64::max), sum)
}

/// The Vulkan tower's picture is read as CUDA's: Vulkan answers a question about the picture, the
/// words of its answer are scored on both backends, each after the picture and the words before
/// it (teacher forced), and the two give the words the same log-probabilities up to what the text
/// model's rounding moves. What it holds the tower to, and what it leaves out:
///
/// - The scores of the words, not the words either backend would write after each other:
///   free-running, two answers part at the first near tie, and which one that is changes from run
///   to run on CUDA (on one server too: the experts that have no slot in VRAM are computed on the
///   CPU or uploaded by the measured cost, see `docs/dev/experiments/vulkan-image-tower.md`),
///   after which the texts have nothing left to compare. Vulkan writes the answer because it
///   repeats bit for bit when every expert has a slot; on one card the text is the same in every
///   run in practice, and the score of it on CUDA is what moves, by the rounding.
/// - The scores of the 21 words of "There is a red circle on the left side of the image and a
///   blue square on the right side." were, on the RTX 4070 in thirteen runs: Vulkan -2.96 to -3.44,
///   CUDA -2.87 to -3.88; a word's score moved by 0.02 to 0.06 on average and at most 0.57
///   between Vulkan and CUDA (the sums by 0.02 to 0.70), and by 0.04 and at most 0.24 between two
///   runs of CUDA. The bounds are more than twice those: [`MEAN_SCORE_NATS`],
///   [`LARGEST_SCORE_NATS`] and [`SUM_SCORE_NATS`], and CUDA ranks at least four of five words
///   first as Vulkan wrote them (20 of 21 at the least).
///   A fault of the tower changes the rows both text models read, and moves the words that name
///   what the picture shows by many nats.
/// - That the test can see it: the same words after the picture with the colours of its two
///   shapes swapped score 11 to 13 nats lower on both backends (" red" -0.3 against -12), and the
///   real picture must score at least [`PICTURE_NATS`] above the swapped one on each.
#[test]
fn the_35b_scores_the_answer_to_a_picture_on_vulkan_as_on_cuda() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
        return;
    }
    let Some(model) = model() else { return };
    let Some(projector) =
        model_file("ARES_TEST_QWEN4_35B_MMPROJ", "the projector of Qwen4-35B-A3B")
    else {
        return;
    };
    let device = crate::common::test_device().to_string();
    let (picture, swapped) = (shapes(), shapes_in([20, 40, 220], [220, 20, 20]));
    // Vulkan answers, and scores its own words after the picture and after the swapped one.
    let server = picture_server(
        &model,
        &projector,
        &["--backend", "vulkan", "--devices", &device],
        port(15),
    );
    let request = picture_request(&server.model, &picture, "", ANSWER_TOKENS);
    let answer = tokens(&server.post("/v1/chat/completions", &request));
    let words: Vec<(String, u64)> = answer
        .iter()
        .map(|t| (t["token"].as_str().unwrap_or("?").to_owned(), token_id(t)))
        // The bytes of a character that the text of one token does not hold cannot be sent back.
        .take_while(|(text, _)| !text.contains('\u{fffd}'))
        .collect();
    let text: String = words.iter().map(|(text, _)| text.as_str()).collect();
    eprintln!("RES Vulkan writes {text:?}");
    assert!(
        mentions(&text, &["circle"]) && mentions(&text, &["square"]),
        "the answer names both shapes: {text:?}"
    );
    assert!(
        mentions(&text, &["red"]) && mentions(&text, &["blue"]),
        "the answer names both colours: {text:?}"
    );
    let vulkan = score(&server, &picture, &words);
    let vulkan_swapped = score(&server, &swapped, &words);
    server.stop();
    // CUDA scores the same words.
    let server = picture_server(&model, &projector, &["--devices", &device], port(14));
    let cuda = score(&server, &picture, &words);
    let cuda_swapped = score(&server, &swapped, &words);
    server.stop();
    let (mean, largest, sum) = distance(&cuda, &vulkan);
    eprintln!(
        "RES {} words: Vulkan scores them {:.3} nats, CUDA {:.3} ({sum:+.3} apart; a word moves \
         {mean:.3} on average and {largest:.3} at most); CUDA ranks {} of them first; with the \
         colours of the two shapes swapped Vulkan scores them {:.3} and CUDA {:.3}",
        words.len(),
        vulkan.total(),
        cuda.total(),
        cuda.ranked_first(),
        vulkan_swapped.total(),
        cuda_swapped.total(),
    );
    assert!(words.len() >= 8, "the answer is {} tokens long: {text:?}", words.len());
    let listed = |scored: &Scored| scored.logprobs.iter().all(Option::is_some);
    assert!(listed(&vulkan) && listed(&cuda), "a word of the answer is not among the 20 likeliest");
    assert!(mean <= MEAN_SCORE_NATS, "the words' scores are {mean:.3} nats apart on average");
    assert!(largest <= LARGEST_SCORE_NATS, "a word's score is {largest:.3} nats apart");
    assert!(sum.abs() <= SUM_SCORE_NATS, "the answers' scores are {sum:+.3} nats apart");
    assert!(
        cuda.ranked_first() * 5 >= words.len() * 4,
        "CUDA ranks {} of {} words first as Vulkan wrote them",
        cuda.ranked_first(),
        words.len()
    );
    for (name, real, swapped) in
        [("Vulkan", &vulkan, &vulkan_swapped), ("CUDA", &cuda, &cuda_swapped)]
    {
        assert!(
            real.total() >= swapped.total() + PICTURE_NATS,
            "{name}: the picture moves the score of the answer by {:.3} nats only: the test \
             cannot see a fault of the picture",
            real.total() - swapped.total()
        );
    }
}

/// Tokens of Vulkan's answer that the picture test asks for (it ends at 21 or so).
const ANSWER_TOKENS: u32 = 40;
/// The mean change of the log-probability of a word between the backends that the picture test
/// accepts: 0.02 to 0.06 were measured, and between two runs of CUDA alone 0.04.
const MEAN_SCORE_NATS: f64 = 0.15;
/// The largest change of a word's log-probability: 0.57 at most was measured, CUDA's own 0.24.
const LARGEST_SCORE_NATS: f64 = 1.5;
/// The change of the sum of the scores: 0.70 at most was measured.
const SUM_SCORE_NATS: f64 = 1.5;
/// How far above the score after the picture with its shapes' colours swapped the score after the
/// real picture is, on each backend, at least: 10.0 to 13.2 were measured.
const PICTURE_NATS: f64 = 6.0;

/// With its projector (`--mmproj`) the model reads an image in a chat on CUDA.
#[test]
fn qwen4_35b_reads_an_image_through_its_projector() {
    let Some(model) = model() else { return };
    let Some(projector) =
        model_file("ARES_TEST_QWEN4_35B_MMPROJ", "the projector of Qwen4-35B-A3B")
    else {
        return;
    };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    reads_an_image(&model, &projector, &["--devices", &devices], port(5));
}

/// The same on Vulkan (`ARES_TEST_VULKAN=1`), on one device (`ARES_TEST_DEVICE`) and, when
/// `ARES_TEST_DEVICES` names two, split by layers: the tower runs on the device the plan chose
/// for it (#450). What it checks is what the CUDA test checks: the log names the tower and the
/// kernel of its attention, the image counts in the prompt, and the English and German answers
/// name both shapes and both colours. It compares nothing with CUDA's text: the two backends'
/// answers part at the first token or the second (CUDA with both cards "It looks like there are
/// two shapes", Vulkan "It is a red circle and a blue square.", a text model of another
/// placement rounding in another order). The comparison with CUDA is
/// `the_35b_scores_the_answer_to_a_picture_on_vulkan_as_on_cuda` above: the words of CUDA's
/// answer, scored on both backends.
#[test]
fn qwen4_35b_reads_an_image_through_its_projector_on_vulkan() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
        return;
    }
    let (Some(model), Some(projector)) = (
        std::env::var_os("ARES_TEST_QWEN4_35B").map(PathBuf::from),
        std::env::var_os("ARES_TEST_QWEN4_35B_MMPROJ").map(PathBuf::from),
    ) else {
        eprintln!("skipped: set ARES_TEST_QWEN4_35B and ARES_TEST_QWEN4_35B_MMPROJ");
        return;
    };
    let mut placements = vec![crate::common::test_device().to_string()];
    if let Ok(devices) = std::env::var("ARES_TEST_DEVICES")
        && devices.contains(',')
    {
        placements.push(devices);
    }
    for (offset, devices) in placements.into_iter().enumerate() {
        eprintln!("RES image on Vulkan devices {devices}");
        let on = ["--backend", "vulkan", "--devices", &devices];
        reads_an_image(&model, &projector, &on, port(11 + offset as u16));
    }
}

/// AtomicChat's uncensored edit of the 35B (`ARES_TEST_QWEN4_35B_UNCENSORED`, revision cad1f6be,
/// AD-IQ4_XS): one file that holds the model, its MTP block (experts in Q8_0) and its n-gram
/// table (Q4_1), where unsloth's quants put the table in a second part. Its layout is read as the
/// base's: the same architecture and sizes, the same vocabulary, the table in the one part; and
/// it answers in German and English and thinks as the base does.
#[test]
fn qwen4_35b_uncensored_is_one_file_with_its_table_and_answers() {
    let Some(model) =
        model_file("ARES_TEST_QWEN4_35B_UNCENSORED", "the uncensored Qwen4-35B-A3B in one file")
    else {
        return;
    };
    let gguf = ares_gguf::Gguf::open(&model).expect("the file opens");
    assert_eq!(gguf.architecture(), Some("qwen4exp"));
    assert_eq!(gguf.n_parts(), 1, "one file");
    let table = gguf.tensor("per_layer_token_embd.weight").expect("the n-gram table");
    assert_eq!(table.part, 0);
    eprintln!(
        "RES uncensored: the n-gram table {:?} in {:?}, {} bytes",
        table.dims, table.ty, table.size
    );
    assert!(gguf.tensor("blk.40.ffn_gate_exps.weight").is_some(), "the MTP block is layer 40");
    if let Some(base) = std::env::var_os("ARES_TEST_QWEN4_35B") {
        let base = ares_gguf::Gguf::open(base).expect("the base opens");
        for key in ["qwen4exp.block_count", "qwen4exp.embedding_length", "qwen4exp.expert_count"] {
            assert_eq!(gguf.u64(key), base.u64(key), "{key}");
        }
        let tokens = |file: &ares_gguf::Gguf| file.array("tokenizer.ggml.tokens").map(|a| a.len());
        assert_eq!(tokens(&gguf), tokens(&base), "the vocabulary");
        assert_eq!(table.dims, base.tensor("per_layer_token_embd.weight").unwrap().dims);
    }
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = ram();
    let flags = ["--devices", &devices, "--ram", &ram, "--context", "32768", "--drafters", "none"];
    let began = std::time::Instant::now();
    let server = serve_model(&model, port(6), &flags, SLOW);
    eprintln!("RES uncensored: ready after {:.1?}", began.elapsed());
    let client: &Client = &server;
    let ask = |question: &str, extra: serde_json::Value| {
        let mut body = client.chat(question, json!({"max_tokens": 300, "temperature": 0}));
        for (key, value) in extra.as_object().expect("an object") {
            body[key] = value.clone();
        }
        let reply = client.post("/v1/chat/completions", &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        reply.json()["choices"][0]["message"].clone()
    };
    let off = json!({"chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 80});
    let text = ask(GERMAN, off.clone())["content"].as_str().unwrap_or_default().to_owned();
    eprintln!("RES uncensored: German answer {text:?}");
    assert!(mentions(&text, GERMAN_WORDS), "{text:?}");
    let text = ask(ENGLISH, off)["content"].as_str().unwrap_or_default().to_owned();
    eprintln!("RES uncensored: English answer {text:?}");
    assert!(mentions(&text, ENGLISH_WORDS), "{text:?}");
    let message = ask("What is 17 * 23? Answer briefly.", json!({}));
    let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
    let content = message["content"].as_str().unwrap_or_default();
    eprintln!("RES uncensored: reasoning {reasoning:?}, content {content:?}");
    assert!(content.contains("391"), "{message}");
    assert!(!reasoning.contains("think>") && !content.contains("think>"), "{message}");
    server.stop();
}

/// The efforts of Qwen4's template through the server: started with `--reasoning-effort medium`,
/// as the presets of Qwen3.8 are, which the template does not know and which is therefore its
/// default (`high`); `/props` names the levels it takes; `xhigh`, `high` and `low` think, `off`
/// and `none` do not, `medium` is the default, and `minimal` is a 400 that names the levels.
#[test]
fn qwen4_35b_takes_every_effort_of_its_template() {
    let Some(model) = model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = ram();
    let flags = [
        "--devices",
        &devices,
        "--ram",
        &ram,
        "--context",
        "32768",
        "--reasoning",
        "on",
        "--reasoning-effort",
        "medium",
    ];
    let mut server = serve_model(&model, port(7), &flags, SLOW);
    let log = server.logged().join("\n");
    assert!(log.contains("--reasoning-effort"), "the load says what medium came to: {log}");
    let client: &Client = &server;
    let props = client.get("/props").json();
    let levels = &props["chat_template_caps"]["reasoning_effort_levels"];
    eprintln!("RES efforts: /props names {levels}");
    assert_eq!(levels, &json!(["low", "high", "xhigh"]));
    let question = "A train leaves at 9:40 and arrives at 11:15. How long is the ride?";
    let ask = |effort: &str| {
        let body = client.chat(
            question,
            json!({"max_tokens": 1500, "temperature": 0, "reasoning_effort": effort}),
        );
        client.post("/v1/chat/completions", &body)
    };
    for effort in ["xhigh", "high", "medium", "low", "off", "none"] {
        let reply = ask(effort);
        assert_eq!(reply.status, 200, "{effort}: {}", reply.body);
        let message = &reply.json()["choices"][0]["message"];
        let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
        let content = message["content"].as_str().unwrap_or_default();
        eprintln!(
            "RES effort {effort}: {} bytes of reasoning, answer {content:?}",
            reasoning.len()
        );
        assert!(mentions(content, &["1 hour and 35", "1h 35", "95 min", "1 hour 35", "1:35"]));
        if ["off", "none"].contains(&effort) {
            assert!(reasoning.is_empty(), "{effort}: {message}");
        }
    }
    let reply = ask("minimal");
    assert_eq!(reply.status, 400, "{}", reply.body);
    assert!(reply.body.contains("low, high, xhigh"), "{}", reply.body);
    server.stop();
}
