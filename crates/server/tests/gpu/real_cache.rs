//! The prompt cache in RAM and on SSD on real devices: what leaves the
//! devices is kept in RAM and comes back from there; `ares --cache <dir>`
//! writes what is worth keeping when the server stops or the model is
//! unloaded (and what leaves RAM), and a prompt that starts with it resumes
//! from the drive after a restart of the server, and after the model was
//! unloaded and loaded again in router mode, with the reply of the first run.
//!
//! Needs `ARES_TEST_CUDA=1`; the small model is the synthetic `qwen35` file.
//! `ARES_TEST_DEVICE` names the device of the small model
//! (default 0), `ARES_TEST_PORT` the first of the ports on 127.0.0.1 the tests
//! listen on (default 18970) and `ARES_TEST_CACHE_DIR` the directory the
//! stores are made in (default: the tests' directory under the build's). The
//! test over two devices needs `ARES_TEST_QWEN38_27B_IQ2` (Qwen3.8-27B
//! IQ2_XXS), which it splits over devices 0 and 1 with K and V in `q5`, the
//! formats that keep new pages in another form than old ones; with one device
//! it skips. The test of Muse Glimmer's sliding window needs `ARES_TEST_MUSE_IQ2`
//! (Muse Glimmer 1.5 30B in IQ2_XXS). The test of a mixture of experts runs on
//! each one named:
//! Qwen3.8-Flash-Next (`ARES_TEST_FLASH_NEXT`, the first of its two files) and
//! Qwen4-35B-A3B (`ARES_TEST_QWEN4_35B`, the first part of its split file), on
//! the devices of `ARES_TEST_DEVICES` (default both).
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test --release -p ares-server --test gpu real_cache -- --test-threads=1 --nocapture
//! ```
//!
//! The prompts are lists of facts. On a real model the replies copy from them,
//! so that the tokens follow with a wide margin, and a reply must be the same
//! text. The synthetic model (the unbiased `Shape::served`, not the printable
//! head) writes arbitrary bytes that depend on the whole context: its replies
//! are compared by their tokens and log-probabilities, and a different token
//! passes only where both runs have the two tokens at the same near tie. A
//! state that came back wrong gives another distribution and fails.

use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::common::fresh;
use crate::common::process::{Client, Server, ares, drafters_of};
use crate::common::{
    PICK_TOP, compared_model_file, model_file, picks_of, small_model_file, test_device,
};
use ares_testing::picks::{TokenPick, assert_close};
use serde_json::json;

/// How long anything may take before a test fails instead of hanging.
const LIMIT: Duration = Duration::from_secs(300);

fn port(offset: u16) -> u16 {
    crate::common::process::port(18970, offset)
}

/// A fresh directory for a test's store and files.
fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("ARES_TEST_CACHE_DIR")
        .map_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")), PathBuf::from);
    fresh(base.join(name))
}

/// `ares` with `args`, started on `port`.
fn serve(args: &[String], port: u16) -> Server {
    let mut command = ares();
    command.args(args).args(["--port", &port.to_string()]);
    Server::start(command, LIMIT)
}

/// What a completion said, how much of its prompt came from the cache, and
/// the milliseconds from the request's arrival to its first token.
#[derive(Debug)]
struct Said {
    text: String,
    prompt_tokens: u64,
    cached_tokens: u64,
    first_ms: f64,
    /// The tokens of the reply, in order, with their log-probabilities and the
    /// most probable tokens at each place.
    picks: Vec<TokenPick>,
}

/// The most probable continuation of `prompt` by `model`, `max_tokens` long
/// at most. A real model's reply ends at its line; the synthetic model writes
/// bytes, and its reply is `max_tokens` long whatever they are.
fn complete(server: &Client, model: &str, prompt: &str, max_tokens: u32, real: bool) -> Said {
    let mut body = json!({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "n_probs": PICK_TOP,
    });
    if real {
        body["stop"] = json!(["\n"]);
    } else {
        body["ignore_eos"] = json!(true);
    }
    let reply = server.post("/v1/completions", &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let reply = reply.json();
    let usage = &reply["usage"];
    let picks = picks_of(
        reply["choices"][0]["logprobs"]["content"].as_array().expect("the token probabilities"),
    );
    Said {
        text: reply["choices"][0]["text"].as_str().expect("a text").to_owned(),
        prompt_tokens: usage["prompt_tokens"].as_u64().expect("prompt tokens"),
        cached_tokens: usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0),
        first_ms: reply["timings"]["prompt_ms"].as_f64().unwrap_or(f64::NAN),
        picks,
    }
}

/// Checks that two replies to the same prompt are the same: on a real model
/// (`real`) the same text, as the tokens follow with a wide margin; on the
/// synthetic model the same tokens and log-probabilities up to the server's
/// rounding (fast products differ a little with the size of a step), where a
/// different token must be a near tie of both runs' distributions. A cache that
/// restored the wrong state gives another distribution.
#[track_caller]
fn assert_same(what: &str, got: &Said, want: &Said, real: bool) {
    if real {
        assert_eq!(got.text, want.text, "{what}");
    }
    // Measured up to 0.14 nats on the cards, run to run (a prompt of 4400 tokens
    // is prefilled in steps whose size depends on the timing, and fast products
    // round a step of another size differently); a wrong context fails at this
    // limit for all of the 20 pairs of `qwen35_synthetic`'s host test (also at 3e-1, the limit of
    // the batching and RAM tests, which measure up to 0.17).
    assert_close(what, &got.picks, &want.picks, 2e-1);
}

/// Waits until nothing waits for the writer. Returns the pages written.
fn settled(server: &Client) -> u64 {
    let deadline = Instant::now() + LIMIT;
    loop {
        if server.metric("cache_ssd_pending") == 0 {
            return server.metric("cache_ssd_pages_written_total");
        }
        assert!(Instant::now() < deadline, "the store never came to rest");
        thread::sleep(Duration::from_millis(100));
    }
}

/// A list of `lines` facts that only `seed` decides, and a question about
/// one of them that the list answers.
fn facts(seed: u64, lines: u32) -> String {
    let mut text = String::from("The codes of the stations along the line:\n");
    for i in 0..lines {
        let code = (u64::from(i) * 7919 + seed * 104_729) % 9000 + 1000;
        text.push_str(&format!("Station {} has the code {code}.\n", i + 1));
    }
    text
}

fn code_of(seed: u64, station: u32) -> u64 {
    (u64::from(station - 1) * 7919 + seed * 104_729) % 9000 + 1000
}

fn question(station: u32) -> String {
    format!(
        "Question: which code does station {station} have?\nAnswer: Station {station} has the code"
    )
}

fn args(model: &Path, rest: &[&str]) -> Vec<String> {
    let mut args = vec!["--model".to_owned(), model.display().to_string()];
    args.extend(rest.iter().map(|arg| (*arg).to_owned()));
    if let Some(drafters) = drafters_of(model).filter(|_| !rest.contains(&"--drafters")) {
        args.extend(["--drafters".to_owned(), drafters.to_owned()]);
    }
    args
}

fn turns(
    server: &Client,
    model: &str,
    seed: u64,
    lines: u32,
    real: bool,
) -> (String, Said, String, Said) {
    let first = format!("{}{}", facts(seed, lines), question(7));
    let one = complete(server, model, &first, 12, real);
    if real {
        assert!(one.text.contains(&code_of(seed, 7).to_string()), "{one:?}");
    }
    let second = format!("{first}{}\n{}", one.text, question(lines - 3));
    let two = complete(server, model, &second, 12, real);
    if real {
        assert!(two.text.contains(&code_of(seed, lines - 3).to_string()), "{two:?}");
    }
    (first, one, second, two)
}

/// The lines of facts in a conversation, for a context of 10240 tokens that
/// holds two of them and not five. A real tokenizer makes about 15 tokens of
/// a line (330 lines: 4900 tokens of the 27B's); the synthetic byte-level one
/// about 31 (140 lines: 4350).
fn lines(real: bool) -> u32 {
    if real { 330 } else { 140 }
}

fn name_of(model: &Path) -> String {
    model.file_stem().unwrap().to_string_lossy().into_owned()
}

/// One model on its devices with `flags`: a conversation is computed, which
/// RAM and the devices hold, so nothing is written; the server stops, which
/// writes it, and the second turn resumes from the drive with the reply of
/// the first run; then other conversations take the pages of the pool, and
/// the first one comes back from RAM, still without a write.
fn resumes_after_a_restart_and_after_eviction(
    model: &Path,
    flags: &[&str],
    tag: &str,
    at: u16,
    real: bool,
) {
    let dir = scratch(tag);
    let cache = dir.display().to_string();
    let name = name_of(model);
    let lines = lines(real);
    let with_cache: Vec<&str> = flags.iter().copied().chain(["--cache", &cache]).collect();

    // What a server without the store says: the reference for every reply.
    let plain = serve(&args(model, flags), port(at));
    let (_, _, second, reference) = turns(&plain, &name, 1, lines, real);
    assert_eq!(plain.metric("cache_ssd_pages_written_total"), 0);
    plain.stop();

    let server = serve(&args(model, &with_cache), port(at));
    let (_, one, _, two) = turns(&server, &name, 1, lines, real);
    assert_eq!(one.cached_tokens, 0);
    assert!(two.cached_tokens > 2048, "the second turn starts from the first: {two:?}");
    assert_same("the second turn with and without the store", &two, &reference, real);
    // Nothing is written while the devices and RAM hold the conversation.
    assert_eq!(settled(&server), 0);
    assert_eq!(server.metric("cache_ssd_written_bytes_total"), 0);
    assert_eq!(server.metric("cache_ssd_pages_read_total"), 0);
    let log = server.stop();
    assert!(log.iter().any(|line| line.contains("prompt cache on SSD")), "{log:#?}");

    // A new process: the devices hold nothing of the conversation, and the
    // drive what the last one wrote when it stopped.
    let mut server = serve(&args(model, &with_cache), port(at));
    let stored = server.metric("cache_ssd_bytes");
    assert!(stored >= u64::from(lines) * 8 / 128 * 4096, "{stored} bytes on the drive: {log:#?}");
    eprintln!("{tag}: {} prompt tokens, {stored} bytes written at the stop", two.prompt_tokens);
    let began = Instant::now();
    let again = complete(&server, &name, &second, 12, real);
    let took = began.elapsed();
    assert_same("the reply after a restart", &again, &reference, real);
    assert!(again.cached_tokens > 2048, "{again:?}");
    let read = server.metric("cache_ssd_pages_read_total");
    assert!(read > 0 && server.metric("cache_ssd_checkpoints_read_total") >= 1);
    eprintln!(
        "{tag}: after a restart {} of {} prompt tokens came from the drive ({read} pages, {} \
         bytes) and the reply took {took:.2?}",
        again.cached_tokens,
        again.prompt_tokens,
        server.metric("cache_ssd_read_bytes_total")
    );

    // Other conversations until the pool has given up the first one's pages,
    // which RAM keeps: they come back from there, and nothing is written.
    for seed in 2..6 {
        turns(&server, &name, seed, lines, real);
    }
    let before = server.metric("cache_ram_pages_read_total");
    let back = complete(&server, &name, &second, 12, real);
    assert_same("the reply after eviction", &back, &reference, real);
    assert!(back.cached_tokens > 2048, "{back:?}");
    let read = server.metric("cache_ram_pages_read_total") - before;
    assert!(read > 0, "the pages came back from RAM: {:#?}", server.logged());
    assert!(server.metric("cache_ram_pages_in_total") > 0);
    assert_eq!(settled(&server), 0, "nothing was written while RAM held it");
    eprintln!("{tag}: after eviction {read} pages came back from RAM");
    server.stop();
}

#[test]
fn a_conversation_resumes_from_ssd_after_a_restart_and_after_eviction() {
    let Some(small) = compared_model_file() else { return };
    let device = test_device().to_string();
    // A context that holds two of the conversations and not five.
    let flags = ["--devices", &device, "--context", "10240", "--parallel", "2"];
    resumes_after_a_restart_and_after_eviction(&small, &flags, "cache-small", 0, false);
}

#[test]
fn the_next_turn_after_a_restart_resumes_after_the_last_reply() {
    // Counts of cached tokens only, and the reply must read back as the tokens it
    // was written in: the printable head, whose replies are letters.
    let Some(small) = small_model_file() else { return };
    let dir = scratch("cache-last-reply");
    let cache = dir.display().to_string();
    let name = name_of(&small);
    let device = test_device().to_string();
    let flags = ["--devices", &device, "--context", "10240", "--cache", &cache];
    // A conversation of two turns; the server stops after the second reply,
    // whose end state is saved with a record that comes only because the
    // engine runs it as it ends (#81).
    let server = serve(&args(&small, &flags), port(4));
    let (_, _, second, two) = turns(&server, &name, 9, lines(false), false);
    let began = Instant::now();
    server.stop();
    eprintln!("the stop took {:.2?}", began.elapsed());

    // The next turn after a restart resumes after the second reply, not at
    // the second prompt's anchor, which computed the reply's rows again.
    let server = serve(&args(&small, &flags), port(4));
    let third = format!("{second}{}\n{}", two.text, question(100));
    let three = complete(&server, &name, &third, 12, false);
    eprintln!("the third turn: {three:?}, the second prompt had {} tokens", two.prompt_tokens);
    assert!(three.cached_tokens > two.prompt_tokens, "{three:?} after {two:?}");
    server.stop();
}

#[test]
fn pages_in_two_forms_on_two_devices_resume_from_ssd() {
    let Some(model) = model_file("ARES_TEST_QWEN38_27B_IQ2", "a qwen35 file two devices split")
    else {
        return;
    };
    if ares_cuda::devices().map_or(0, |devices| devices.len()) < 2 {
        eprintln!("skipped: needs two devices");
        return;
    }
    let flags = [
        "--devices",
        "0,1",
        "--split",
        "tensor",
        "--context",
        "10240",
        "--parallel",
        "2",
        "--kv",
        "q5",
    ];
    resumes_after_a_restart_and_after_eviction(&model, &flags, "cache-two-forms", 1, true);
}

/// Muse Glimmer's sliding layers keep only their newest 2048 cells, in a ring of the sequence
/// that travels with its checkpoints and not in the cache's pages. The conversation is more
/// than twice as long as the window, so a second turn that got its pages back and not its ring
/// would read another conversation's cells, or none, in those layers. It is asked from the
/// devices after another conversation took the slot's ring, from the drive after a restart and
/// from RAM after eviction, and each reply is the one of a server that computed the turn from
/// nothing. Few rows are replayed each time: a replay of the whole window would write the ring
/// anew and hide one that did not come back. With `q6` a ring has converted tiles and exact ones,
/// and both come back.
#[test]
fn muse_glimmer_resumes_a_conversation_longer_than_its_attention_window() {
    let Some(model) = model_file("ARES_TEST_MUSE_IQ2", "Muse Glimmer 1.5 30B for one card") else {
        return;
    };
    for kv in ["q8", "q6"] {
        glimmer_resumes(&model, kv);
    }
}

fn glimmer_resumes(model: &Path, kv: &str) {
    let cache = scratch(&format!("cache-glimmer-{kv}")).display().to_string();
    let device = test_device().to_string();
    let flags = [
        "--devices",
        &device,
        "--context",
        "10240",
        "--parallel",
        "2",
        "--kv",
        kv,
        "--cache",
        &cache,
    ];
    let own = flags.len() - 2;
    let name = name_of(model);
    // About ten tokens a line: the tokenizer reads up to three digits as one.
    let lines = 460;

    // A server that never saw the conversation says what the second turn is.
    let first = format!("{}{}", facts(1, lines), question(7));
    let plain = serve(&args(model, &flags[..own]), port(5));
    let one = complete(&plain, &name, &first, 12, true);
    plain.stop();
    // It asks for a fact in the middle of the window.
    let asked = lines - 70;
    let second = format!("{first}{}\n{}", one.text, question(asked));
    let plain = serve(&args(model, &flags[..own]), port(5));
    let cold = complete(&plain, &name, &second, 12, true);
    plain.stop();
    assert_eq!(cold.cached_tokens, 0);
    assert!(cold.prompt_tokens > 2 * 2048, "longer than twice the window: {cold:?}");
    assert!(cold.text.contains(&code_of(1, asked).to_string()), "{cold:?}");

    let resumed = |server: &Client, what: &str| {
        let count = |name: &str| server.metric(name);
        let before =
            ["replayed_rows_total", "cache_ram_pages_read_total", "cache_ssd_pages_read_total"]
                .map(|name| (name, count(name)));
        let said = complete(server, &name, &second, 12, true);
        let [replayed, ram, ssd] = before.map(|(name, before)| count(name) - before);
        eprintln!(
            "RES glimmer {kv} {what}: {} of {} prompt tokens from the cache, {replayed} rows replayed, \
             {ram} pages from RAM, {ssd} from the drive, first token after {:.0} ms",
            said.cached_tokens, said.prompt_tokens, said.first_ms
        );
        assert!(said.cached_tokens > 2 * 2048, "{what}: {said:?}");
        assert!(replayed < 256, "{what}: {replayed} rows replayed");
        assert_same(what, &said, &cold, true);
        (ram, ssd)
    };

    let mut server = serve(&args(model, &flags), port(5));
    let rings = server.logged().iter().any(|line| line.contains("per-sequence rings"));
    assert!(rings, "the sliding layers keep their cells in rings: {:#?}", server.logged());
    assert_eq!(complete(&server, &name, &first, 12, true).text, one.text, "the first turn");
    // A shorter conversation takes the slot, and its ring, and leaves the pages of the first.
    turns(&server, &name, 2, 200, true);
    // The partly used page at its end may have left for RAM: the other conversation has such
    // pages too, and the devices keep few of them.
    let (ram, ssd) = resumed(&server, "from the devices");
    assert!(ram <= 1 && ssd == 0, "every full page was on the devices: {ram} and {ssd} came");
    server.stop();

    let server = serve(&args(model, &flags), port(5));
    let (_, ssd) = resumed(&server, "from the drive");
    assert!(ssd > 0, "the pages came from the drive");
    for seed in 2..6 {
        turns(&server, &name, seed, lines, true);
    }
    let (ram, _) = resumed(&server, "from RAM");
    assert!(ram > 16, "the window's pages came from RAM, and not the last alone: {ram}");
    server.stop();
}

#[test]
fn a_model_that_was_unloaded_resumes_from_ssd_when_it_is_loaded_again() {
    let Some(small) = compared_model_file() else { return };
    let dir = scratch("cache-router");
    let ini = dir.join("models.ini");
    let text = format!(
        "[*]\ndevices = {}\ncontext = 10240\nram = 4G\ncache = {}\ncache-size = 2G\n\n\
         [talker]\nmodel = {}\nidle-unload = 3\n",
        test_device(),
        dir.join("store").display(),
        small.display(),
    );
    std::fs::write(&ini, text).unwrap();
    let preset = ["--models-preset".to_owned(), ini.display().to_string()];
    let mut server = serve(&preset, port(2));
    let (_, _, second, two) = turns(&server, "talker", 1, lines(false), false);
    assert!(two.cached_tokens > 2048, "{two:?}");

    // Idle for its time, the model is unloaded, and its caches with it.
    server.until("talker", "unloaded");

    // The next request loads it again; the conversation comes from the drive.
    let again = complete(&server, "talker", &second, 12, false);
    assert_same("the reply after an unload and a reload", &again, &two, false);
    assert!(again.cached_tokens > 2048, "{again:?}");
    let log = server.stop();
    let stores = log.iter().filter(|line| line.contains("prompt cache on SSD")).count();
    assert_eq!(stores, 2, "the store was opened by both loads: {log:#?}");
}

/// The mixtures of experts named for the tests, each with the tag of its
/// scratch directory and its lines: Qwen3.8-Flash-Next (`ARES_TEST_FLASH_NEXT`)
/// and Qwen4-35B-A3B (`ARES_TEST_QWEN4_35B`), which run the same pipeline.
fn mixtures() -> Vec<(&'static str, PathBuf)> {
    [
        ("flash", "ARES_TEST_FLASH_NEXT", "the first file of Qwen3.8-Flash-Next"),
        ("qwen4", "ARES_TEST_QWEN4_35B", "the first part of Qwen4-35B-A3B"),
    ]
    .into_iter()
    .filter_map(|(tag, variable, what)| Some((tag, model_file(variable, what)?)))
    .collect()
}

/// A mixture of experts (each one named, [`mixtures`]) with a RAM limit of 8
/// GiB, most of which the tier of experts takes: a conversation of about 8k
/// tokens is computed from nothing, goes on from the cards, is asked again as
/// an agent's client asks a turn again (#161), comes back after other
/// conversations took the pool (from RAM where the tier leaves the prompt cache
/// room, from the drive otherwise), and after a restart from the drive. Every
/// reply of the second turn is the one a server that never saw the
/// conversation gives (a list of facts: the tokens follow with a wide margin).
/// The time to the first token of each is reported.
#[test]
fn a_mixture_resumes_a_conversation_from_the_cards_from_ram_and_from_ssd() {
    for (tag, model) in mixtures() {
        mixture_resumes_a_conversation(tag, &model);
    }
}

fn mixture_resumes_a_conversation(tag: &str, model: &Path) {
    let dir = scratch(&format!("cache-{tag}"));
    let cache = dir.display().to_string();
    let name = name_of(model);
    // About 8k tokens of facts; a context that holds two such conversations.
    let lines = 660;
    // The devices as `real_flash_next` takes them: `ARES_TEST_DEVICES`, else both cards.
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let flags = ["--devices", &devices, "--ram", "8G", "--context", "20480", "--parallel", "2"];
    let with_cache: Vec<&str> = flags.iter().copied().chain(["--cache", &cache]).collect();
    let first = format!("{}{}", facts(1, lines), question(7));
    let report = |what: &str, said: &Said| {
        eprintln!(
            "RES {tag} {what}: {} of {} prompt tokens from the cache, first token after {:.0} ms",
            said.cached_tokens, said.prompt_tokens, said.first_ms
        );
    };

    // A server that never saw the conversation: the second turn computed
    // from nothing is the reference.
    let plain = serve(&args(model, &flags), port(3));
    let one = complete(&plain, &name, &first, 12, true);
    assert!(one.text.contains(&code_of(1, 7).to_string()), "{one:?}");
    plain.stop();
    let second = format!("{first}{}\n{}", one.text, question(lines - 3));
    let plain = serve(&args(model, &flags), port(3));
    let cold = complete(&plain, &name, &second, 12, true);
    assert!(cold.text.contains(&code_of(1, lines - 3).to_string()), "{cold:?}");
    assert_eq!(cold.cached_tokens, 0);
    report("cold", &cold);
    plain.stop();

    let mut server = serve(&args(model, &with_cache), port(3));
    let plan = server.logged().iter().find(|line| line.contains("plan: RAM")).cloned();
    eprintln!("{plan:?}");
    let again = complete(&server, &name, &first, 12, true);
    assert_eq!(again.text, one.text, "the first turn");
    let replayed = server.metric("replayed_rows_total");
    let cards = complete(&server, &name, &second, 12, true);
    let replayed = server.metric("replayed_rows_total") - replayed;
    report(&format!("from the cards ({replayed} rows replayed)"), &cards);
    assert_eq!(cards.text, cold.text, "the second turn from the cards");
    assert!(cards.cached_tokens > 4096, "{cards:?}");
    // It goes on from the first turn's anchor (the last page boundary of its prompt), which a
    // prompt read layer by layer saves inside its pass: at most a page and the reply are
    // replayed, not the rows from an earlier checkpoint on.
    assert!(replayed < 256, "{replayed} rows replayed for the second turn");

    // The same turn asked again, as an agent's client does after an error
    // (#161): the same reply, from the cache.
    let replayed = server.metric("replayed_rows_total");
    let repeated = complete(&server, &name, &second, 12, true);
    let replayed = server.metric("replayed_rows_total") - replayed;
    report(&format!("asked again ({replayed} rows replayed)"), &repeated);
    assert_eq!(repeated.text, cold.text, "the second turn asked again");
    assert!(repeated.cached_tokens >= cards.cached_tokens, "{repeated:?} after {cards:?}");

    // Two other conversations take the pool.
    for seed in 2..4 {
        let other = format!("{}{}", facts(seed, lines), question(5));
        let said = complete(&server, &name, &other, 12, true);
        assert!(said.text.contains(&code_of(seed, 5).to_string()), "{said:?}");
    }
    let (ram_before, ssd_before) =
        (server.metric("cache_ram_pages_read_total"), server.metric("cache_ssd_pages_read_total"));
    let back = complete(&server, &name, &second, 12, true);
    let from_ram = server.metric("cache_ram_pages_read_total") - ram_before;
    let from_ssd = server.metric("cache_ssd_pages_read_total") - ssd_before;
    report(&format!("after eviction ({from_ram} pages from RAM, {from_ssd} from SSD)"), &back);
    eprintln!(
        "RES {tag}: checkpoints in RAM {} bytes, pages in RAM {} bytes",
        server.metric("checkpoint_ram_bytes"),
        server.metric("cache_ram_bytes")
    );
    assert_eq!(back.text, cold.text, "the second turn after the pool was taken");
    assert!(back.cached_tokens > 4096, "{back:?}");
    server.stop();

    // A new process: the drive has what the last one wrote when it stopped.
    let server = serve(&args(model, &with_cache), port(3));
    let restart = complete(&server, &name, &second, 12, true);
    report("after a restart", &restart);
    assert_eq!(restart.text, cold.text, "the second turn after a restart");
    assert!(restart.cached_tokens > 4096, "{restart:?}");
    assert!(server.metric("cache_ssd_checkpoints_read_total") >= 1);
    server.stop();
}
