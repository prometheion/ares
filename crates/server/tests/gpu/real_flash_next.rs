//! The `ares` binary serving Qwen3.8-Flash-Next over real sockets: it answers
//! in both placements and on one card, drafts with its MTP block, starts from
//! the usage profile of its experts, and reads prompts layer by layer on a split
//! by layers without peer access.
//!
//! Needs `ARES_TEST_CUDA=1`, `ARES_TEST_FLASH_NEXT` (the first part of its
//! split file) and two devices (`ARES_TEST_DEVICES`, default `0,1`); the test
//! of drafts needs its MTP block, `ARES_TEST_FLASH_NEXT_MTP`. `ARES_TEST_FLASH_RAM`
//! is the RAM limit of its servers (default `8G`), `ARES_TEST_PORT` the first
//! of the ports on 127.0.0.1 the tests listen on (default 18951). The tests are
//! slow: a server loads in about 15 seconds, and the first answer comes from
//! experts that are still being fetched.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_FLASH_NEXT=Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
//!     cargo test --release -p ares-server --test gpu real_flash_next -- --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::common::model_file;
use crate::common::process::{Client, ENGLISH, GERMAN, Server, ares, eventually, serve_model};
use crate::common::socket::{Reply, read_events};
use serde_json::json;

fn port(offset: u16) -> u16 {
    crate::common::process::port(18951, offset)
}

/// How long anything may take with the real Flash-Next: a server loads in
/// about 15 seconds, and an answer from experts that are still being fetched
/// can take a minute.
const SLOW: Duration = Duration::from_secs(900);

/// The first part of the split file of Qwen3.8-Flash-Next, or `None` (and a
/// note) when the tests of it are not enabled.
fn flash_model() -> Option<PathBuf> {
    model_file("ARES_TEST_FLASH_NEXT", "the first part of Flash-Next")
}

/// The RAM limit of the servers of Flash-Next (`ARES_TEST_FLASH_RAM`, default
/// `8G`). Without a limit the tier of experts takes what the machine has
/// available less a small headroom, which is the server's default and not
/// what a test that shares the machine with other work should do.
fn flash_ram() -> String {
    std::env::var("ARES_TEST_FLASH_RAM").unwrap_or_else(|_| "8G".to_owned())
}

/// A server on two devices (`ARES_TEST_DEVICES`, default `0,1`) that spread
/// the model as `split` says.
fn flash_server(model: &Path, port: u16, split: &str) -> Server {
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = flash_ram();
    let chat = "enable_thinking=false";
    serve_model(
        model,
        port,
        &["--devices", &devices, "--split", split, "--ram", &ram, "--chat-var", chat],
        SLOW,
    )
}

/// The text of a chat answer, checked to be one.
fn answer(reply: &Reply) -> String {
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()["choices"][0]["message"]["content"].as_str().expect("a text").to_owned()
}

/// The experts of the file and those in a tier, by the load's line "experts: N in the file;
/// V slots in VRAM (..), R in the RAM tier ..".
fn tiers_of(log: &str) -> Option<(u64, u64)> {
    let line = log.lines().find(|l| l.contains(" in the file; "))?;
    let after = |text: &str, key: &str| -> Option<u64> {
        let head = &text[..text.find(key)?];
        head.rsplit(|c: char| !c.is_ascii_digit()).find(|w| !w.is_empty())?.parse().ok()
    };
    let all = after(line, " in the file; ")?;
    let vram = after(line, " slots in VRAM")?;
    let ram = after(line, " in the RAM tier")?;
    Some((all, vram + ram))
}

/// What the process held in RAM after an unload and before it, in GiB, from its line: "...,
/// 181.8 MiB of the process in RAM (8.15 GiB before; the allocator gave back ...)".
fn resident_in(line: &str) -> Option<(f64, f64)> {
    let gib = |text: &str| {
        let mut words = text.split_whitespace();
        let value: f64 = words.next()?.parse().ok()?;
        let unit = match words.next()? {
            "GiB" => 1.0,
            "MiB" => 1.0 / 1024.0,
            "KiB" => 1.0 / (1024.0 * 1024.0),
            "B" => 0.0,
            _ => return None,
        };
        Some(value * unit)
    };
    let (head, tail) = line.split_once(" of the process in RAM (")?;
    let after = gib(head.rsplit(", ").next()?)?;
    let before = gib(tail.split(" before").next()?)?;
    Some((after, before))
}

/// Whether `text` says one of `words`, in any case.
fn mentions(text: &str, words: &[&str]) -> bool {
    let text = text.to_lowercase();
    words.iter().any(|w| text.contains(w))
}

const HASH_TABLE: &str = "Explain in three sentences how a hash table works.";
const GERMAN_WORDS: &[&str] = &["licht", "streu", "rayleigh", "wellenl", "atmosph"];
const ENGLISH_WORDS: &[&str] = &["light", "scatter", "rayleigh", "wavelength", "atmosphere"];

/// Flash-Next through the binary on both devices, in both placements: it
/// answers in German and in English, two requests at once and a request that
/// is cancelled while it streams leave the server able to answer, and the
/// counters say how the experts were found. Both placements need two devices:
/// with one named (`ARES_TEST_DEVICES`) the test is skipped.
#[test]
fn flash_next_answers_in_both_placements() {
    let Some(model) = flash_model() else { return };
    if std::env::var("ARES_TEST_DEVICES").is_ok_and(|d| !d.contains(',')) {
        eprintln!("skipped: both placements need two devices, ARES_TEST_DEVICES names one");
        return;
    }
    for (offset, split, placement) in
        [(0, "tensor", "2 devices on every layer"), (1, "layer", "layers 0..")]
    {
        let mut server = flash_server(&model, port(offset), split);
        let log = server.logged().join("\n");
        assert!(log.contains(placement), "{split}: the plan says where the layers are: {log}");
        assert!(log.contains("plan: RAM"), "{split}: the plan says where the RAM goes: {log}");
        // Where the RAM limit (`ARES_TEST_FLASH_RAM`) leaves experts in no tier, the load says
        // so, and what a larger limit would hold when the machine has the memory.
        let (all, tiers) = tiers_of(&log).expect("the load counts the experts in the tiers");
        assert_eq!(
            log.contains("are in no tier"),
            tiers < all,
            "{split}: the load says what stays on the drive ({tiers} of {all} in a tier)"
        );
        let client: &Client = &server;
        assert_eq!(client.get("/health").body, r#"{"status":"ok"}"#);

        let ask = |question: &str| {
            let body = client.chat(question, json!({"max_tokens": 80, "temperature": 0}));
            client.post("/v1/chat/completions", &body)
        };
        let german = ask(GERMAN);
        let text = answer(&german);
        eprintln!("RES {split}: German answer {text:?}");
        assert!(mentions(&text, GERMAN_WORDS), "{split}: a German answer about light: {text:?}");
        let timings = &german.json()["timings"];
        assert!(timings["predicted_n"].as_u64().unwrap_or(0) >= 10, "{split}: {timings}");
        let text = answer(&ask(ENGLISH));
        eprintln!("RES {split}: English answer {text:?}");
        assert!(mentions(&text, ENGLISH_WORDS), "{split}: an English answer about light: {text:?}");
        // And the answer to another question is the CPU reference's, as far
        // as its first sentence (the reference's greedy tokens are in
        // `/var/tmp/ares-qwen4exp-trace/english.txt`).
        let text = answer(&ask(HASH_TABLE));
        assert!(
            text.starts_with(
                "A hash table stores data by mapping keys to specific indices in an array using a \
                 hash function."
            ),
            "{split}: the reference's first sentence: {text:?}"
        );
        // A request that turns thinking on gets the reasoning apart from the
        // content, and neither has the tags that divide them.
        let body = client.chat(
            ENGLISH,
            json!({
                "max_tokens": 160,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": true},
            }),
        );
        let reply = client.post("/v1/chat/completions", &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let message = &reply.json()["choices"][0]["message"];
        let reasoning = message["reasoning_content"].as_str().unwrap_or("");
        let content = message["content"].as_str().unwrap_or("");
        eprintln!("RES {split}: reasoning {reasoning:?}, content {content:?}");
        assert!(reasoning.len() > 40, "{split}: the thinking is the reasoning: {message}");
        assert!(content.len() > 40, "{split}: and the answer is the content: {message}");
        assert!(!reasoning.contains("think>") && !content.contains("think>"), "{split}: {message}");

        // Two requests at once share the steps.
        let together: Vec<String> = thread::scope(|scope| {
            let handles: Vec<_> = [GERMAN, ENGLISH]
                .into_iter()
                .map(|question| scope.spawn(move || answer(&ask(question))))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(mentions(&together[0], GERMAN_WORDS), "{split}: {:?}", together[0]);
        assert!(mentions(&together[1], ENGLISH_WORDS), "{split}: {:?}", together[1]);

        // A client that goes away in the middle of an answer frees its place.
        let body = client.chat(ENGLISH, json!({"max_tokens": 400, "stream": true}));
        let mut stream = client.send("POST", "/v1/chat/completions", &body.to_string());
        read_events(&mut stream, 3);
        drop(stream);
        eventually("the cancelled request to be counted", || {
            client.metric("requests_cancelled_total") == 1
        });
        let text = answer(&ask(GERMAN));
        assert!(mentions(&text, GERMAN_WORDS), "{split}: after a cancelled request: {text:?}");

        // How the experts were found.
        let (picks, hits) =
            (client.metric("expert_picks_total"), client.metric("expert_hits_total"));
        let misses = client.metric("expert_misses_ram_total")
            + client.metric("expert_misses_disk_total")
            + client.metric("expert_misses_on_their_way_total");
        eprintln!(
            "RES {split}: {picks} picks, {hits} in a slot, {misses} not; {} computed on the CPU, {} uploaded",
            client.metric("expert_cpu_total"),
            client.metric("expert_uploads_total"),
        );
        assert!(picks > 1000 && hits > 0 && hits <= picks, "{split}: {picks} picks, {hits} hits");
        assert_eq!(picks, hits + misses, "{split}: every pick was a hit or a miss");
        assert!(client.metric("steps_total") > 100);
        server.stop();
    }
}

/// Flash-Next with its MTP block (`ARES_TEST_FLASH_NEXT_MTP` names the
/// block's file; without it the test is skipped): the plan says that the
/// block drafts and what it took, the answer to the question the reference
/// answered starts as the reference's does, drafts are verified and some are
/// accepted, and a request that says no drafts gets none.
#[test]
fn flash_next_drafts_with_its_mtp_block() {
    let Some(model) = flash_model() else { return };
    let Some(block) = std::env::var_os("ARES_TEST_FLASH_NEXT_MTP") else {
        eprintln!("skipped: set ARES_TEST_FLASH_NEXT_MTP to the file of Flash-Next's MTP block");
        return;
    };
    let block = block.to_str().expect("a path in UTF-8").to_owned();
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = flash_ram();
    let chat = "enable_thinking=false";
    let mut server = serve_model(
        &model,
        port(3),
        &["--devices", &devices, "--ram", &ram, "--chat-var", chat, "--drafters", &block],
        SLOW,
    );
    let log = server.logged().join("\n");
    for line in log.lines().filter(|l| l.contains("the price of a step") || l.contains("tiers")) {
        eprintln!("LOG {line}");
    }
    assert!(log.contains("MTP block") && log.contains("drafts"), "the plan names it: {log}");
    assert!(log.contains("experts share the tiers"), "and what it took: {log}");
    let client: &Client = &server;
    let ask = |question: &str, draft: bool| {
        let body =
            client.chat(question, json!({"max_tokens": 80, "temperature": 0, "draft": draft}));
        client.post("/v1/chat/completions", &body)
    };
    let first = answer(&ask(HASH_TABLE, true));
    eprintln!("RES drafts: {first:?}");
    assert!(
        first.starts_with(
            "A hash table stores data by mapping keys to specific indices in an array using a \
             hash function."
        ),
        "the reference's first sentence: {first:?}"
    );
    let text = answer(&ask(GERMAN, true));
    assert!(mentions(&text, GERMAN_WORDS), "a German answer about light: {text:?}");
    // The same question again: the n-gram drafter has the answer.
    let again = answer(&ask(HASH_TABLE, true));
    assert!(again.starts_with("A hash table stores data"), "the second time: {again:?}");
    let (proposed, accepted) =
        (client.metric("drafts_proposed_total"), client.metric("drafts_accepted_total"));
    eprintln!("RES drafts: {proposed} verified, {accepted} accepted");
    assert!(proposed > 0 && accepted > 0, "{proposed} drafts verified, {accepted} accepted");
    assert!(accepted <= proposed);
    // A request that says no gets none, and the same kind of answer.
    let plain = answer(&ask(HASH_TABLE, false));
    assert_eq!(client.metric("drafts_proposed_total"), proposed, "a request without drafts");
    assert!(plain.starts_with("A hash table stores data"), "without drafts: {plain:?}");
    let (picks, hits) = (client.metric("expert_picks_total"), client.metric("expert_hits_total"));
    let misses = client.metric("expert_misses_ram_total")
        + client.metric("expert_misses_disk_total")
        + client.metric("expert_misses_on_their_way_total");
    assert_eq!(picks, hits + misses, "every pick, the block's included, was a hit or a miss");
    server.stop();
}

/// Flash-Next through the binary on one device, where nearly half of the
/// experts are in no tier and come from the file while it answers: the
/// answers are the ones of two devices, the reference's first sentence
/// included, and the counters say that experts were read from the file.
/// SIGTERM with a request in flight, as llama-swap stops a model: the request
/// runs on through the grace and is ended, the model is unloaded with its
/// tier of experts, and the server exits 0 without a panic on the way (the
/// release build aborts on one; a user's SIGTERM ended in SIGABRT). On the
/// first device, with what was computed written to a prompt cache on the SSD
/// as the model goes.
#[test]
fn flash_next_stops_in_order_on_sigterm_with_a_request_in_flight() {
    let Some(model) = flash_model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0".to_owned());
    let device = devices.split(',').next().unwrap_or("0").to_owned();
    let cache = std::env::temp_dir().join(format!("ares-flash-sigterm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    let ram = flash_ram();
    let flags = [
        "--devices",
        &device,
        "--ram",
        &ram,
        "--chat-var",
        "enable_thinking=false",
        "--cache",
        cache.to_str().expect("a path"),
    ];
    let mut server = serve_model(&model, port(5), &flags, SLOW);
    // A request that ends, so that the unload has a text to write.
    let body = server.chat(GERMAN, json!({"max_tokens": 40, "temperature": 0}));
    assert_eq!(server.post("/v1/chat/completions", &body).status, 200);
    let question = format!("{ENGLISH} Then write a long story about the sea.");
    let body = server.chat(&question, json!({"stream": true, "max_tokens": 4000}));
    let mut stream = server.send("POST", "/v1/chat/completions", &body.to_string());
    let mut raw = read_events(&mut stream, 5);

    let signalled = Instant::now();
    server.signal("TERM");
    server.wait_for_log("no new connections");
    std::io::Read::read_to_end(&mut stream, &mut raw).unwrap();
    let status = server.wait_exit();
    let took = signalled.elapsed();
    let log = server.logged().join("\n");
    let _ = std::fs::remove_dir_all(&cache);
    eprintln!("RES sigterm: stopped in {:.1} s", took.as_secs_f64());
    assert!(status.success(), "a clean stop: {status:?}\n{log}");
    assert!(!log.contains("panicked"), "a panic on the way: {log}");
    assert!(log.contains("threads joined, devices released"), "{log}");
    assert!(log.trim_end().ends_with("stopped"), "{log}");
    // Within the grace of 30 s, the unload and the write of the cache, and
    // well within the 180 s llama-swap gives.
    assert!(took < Duration::from_secs(150), "{took:?}\n{log}");
}

#[test]
fn flash_next_answers_on_one_card() {
    let Some(model) = flash_model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0".to_owned());
    let device = devices.split(',').next().unwrap_or("0").to_owned();
    let ram = flash_ram();
    let mut server = serve_model(
        &model,
        port(2),
        &["--devices", &device, "--ram", &ram, "--chat-var", "enable_thinking=false"],
        SLOW,
    );
    let log = server.logged().join("\n");
    assert!(log.contains("plan: RAM"), "the plan says where the RAM goes: {log}");
    let client: &Client = &server;
    assert_eq!(client.get("/health").body, r#"{"status":"ok"}"#);
    let ask = |question: &str| {
        let body = client.chat(question, json!({"max_tokens": 80, "temperature": 0}));
        client.post("/v1/chat/completions", &body)
    };
    let german = ask(GERMAN);
    let text = answer(&german);
    eprintln!("RES one card: German answer {text:?}; timings {}", german.json()["timings"]);
    assert!(mentions(&text, GERMAN_WORDS), "a German answer about light: {text:?}");
    let text = answer(&ask(ENGLISH));
    eprintln!("RES one card: English answer {text:?}");
    assert!(mentions(&text, ENGLISH_WORDS), "an English answer about light: {text:?}");
    let text = answer(&ask(HASH_TABLE));
    assert!(
        text.starts_with(
            "A hash table stores data by mapping keys to specific indices in an array using a \
             hash function."
        ),
        "the reference's first sentence: {text:?}"
    );
    // The same question again finds its experts in the tiers.
    let disk_before = client.metric("expert_misses_disk_total");
    let text = answer(&ask(HASH_TABLE));
    assert!(text.starts_with("A hash table stores data"), "the second time: {text:?}");
    let disk_again = client.metric("expert_misses_disk_total") - disk_before;

    let (picks, hits) = (client.metric("expert_picks_total"), client.metric("expert_hits_total"));
    let (ram, disk, coming) = (
        client.metric("expert_misses_ram_total"),
        client.metric("expert_misses_disk_total"),
        client.metric("expert_misses_on_their_way_total"),
    );
    eprintln!(
        "RES one card: {picks} picks, {hits} in a slot, {ram} from RAM, {disk} from the file \
         ({disk_again} of them when the last question was asked again), {coming} on their way"
    );
    assert!(picks > 1000 && hits > 0 && hits <= picks, "{picks} picks, {hits} hits");
    assert_eq!(picks, hits + ram + disk + coming, "every pick was a hit or a miss");
    assert!(disk > 0, "one card does not hold the model: experts came from the file");
    assert!(client.metric("steps_total") > 100);
    server.stop();
}

/// Flash-Next keeps a usage profile of its experts in the `--cache` directory:
/// the first start has none, reads the warm-up text and writes the profile;
/// the next start fills the tiers from it instead of the warm-up and answers
/// as the reference does; a stop while the tiers fill from it ends the fill;
/// a damaged profile is ignored and written anew.
#[test]
fn flash_next_starts_from_the_usage_profile_of_its_experts() {
    let Some(model) = flash_model() else { return };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("flash-profile");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = flash_ram();
    let start = || {
        let flags = [
            "--devices",
            devices.as_str(),
            "--ram",
            ram.as_str(),
            "--chat-var",
            "enable_thinking=false",
            "--cache",
            dir.to_str().expect("a path in UTF-8"),
        ];
        let begun = Instant::now();
        let mut server = serve_model(&model, port(4), &flags, SLOW);
        let line = server
            .logged()
            .iter()
            .find(|line| line.contains("expert profile"))
            .cloned()
            .unwrap_or_else(|| panic!("a line about the profile: {:#?}", server.logged()));
        eprintln!("RES profile: listening after {:.1} s; {line}", begun.elapsed().as_secs_f64());
        (server, line)
    };
    let profile = || -> Vec<PathBuf> {
        std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "experts"))
            .collect()
    };
    let hash_table = |server: &Server| {
        let body = server.chat(HASH_TABLE, json!({"max_tokens": 80, "temperature": 0}));
        let reply = server.post("/v1/chat/completions", &body);
        let text = answer(&reply);
        eprintln!("RES profile: {text:?}; timings {}", reply.json()["timings"]);
        assert!(
            text.starts_with(
                "A hash table stores data by mapping keys to specific indices in an array using \
                 a hash function."
            ),
            "the reference's first sentence: {text:?}"
        );
    };

    // No profile: the warm-up fills the tiers, and the profile is written.
    let (mut server, line) = start();
    assert!(line.contains("none for this model file"), "{line}");
    assert!(
        server
            .logged()
            .iter()
            .any(|line| line.contains("expert profile") && line.contains("written now")),
        "{:#?}",
        server.logged()
    );
    let written = profile();
    assert_eq!(written.len(), 1, "one profile, in the directory of --cache");
    let first = std::fs::read(&written[0]).unwrap();
    hash_table(&server);
    // A clean stop writes what the requests used.
    server.stop();
    let stopped = std::fs::read(&written[0]).unwrap();
    assert_eq!(stopped.len(), first.len());
    assert_ne!(stopped, first, "the profile has the heat of the request now");

    // The profile fills the tiers, and nothing is warmed up.
    let (server, line) = start();
    assert!(line.contains("found") && line.contains("no warm-up"), "{line}");
    hash_table(&server);
    let (picks, hits) = (server.metric("expert_picks_total"), server.metric("expert_hits_total"));
    eprintln!("RES profile: {picks} picks, {hits} in a slot");
    server.stop();

    // A stop while the tiers fill from it cuts the fill short (GitHub issue
    // #68): the server does not wait for the drive, and gives back all it took.
    let mut command = crate::common::process::ares();
    command.arg("--model").arg(&model).args(["--port", &port(4).to_string()]).args([
        "--devices",
        devices.as_str(),
        "--ram",
        ram.as_str(),
        "--cache",
        dir.to_str().expect("a path in UTF-8"),
        "--drafters",
        "none",
    ]);
    let mut server = Server::spawn(command, SLOW);
    // The price of a step is measured after the fill (768021fe0), so wait for the
    // warm-up phase to begin: the fill is running then.
    server.wait_for_log("load phase warm-up");
    server.signal("TERM");
    let signalled = Instant::now();
    let status = server.wait_exit();
    let took = signalled.elapsed().as_secs_f64();
    let log = server.logged().to_vec();
    let line = log.iter().find(|line| line.contains("expert profile")).cloned();
    eprintln!("RES profile: stopped {took:.1} s after a signal during the fill; {line:?}");
    assert!(status.success(), "a clean stop: {status:?}\n{log:#?}");
    assert!(line.is_some_and(|line| line.contains("cut short: the server stops")), "{log:#?}");
    assert!(log.iter().any(|line| line.contains("released of the")), "{log:#?}");
    assert!(!log.iter().any(|line| line.contains("did not come back")), "{log:#?}");
    assert!(!log.iter().any(|line| line.contains("is still held")), "{log:#?}");
    // The unload counted after the model and its tiers were gone, wherever they went (#157).
    for what in ["the model went on thread", "the tiers of experts went on thread"] {
        assert!(log.iter().any(|line| line.contains(what)), "no \"{what}\": {log:#?}");
    }
    // The RAM tier went with the engine (#68 saw 11.71 GiB before and after): the process
    // keeps a small part of what it held.
    let stopped = log.iter().find(|line| line.contains("threads joined, devices released"));
    let (after, before) = stopped
        .and_then(|line| resident_in(line))
        .unwrap_or_else(|| panic!("the unload says what the process holds in RAM: {log:#?}"));
    eprintln!(
        "RES profile: {after:.2} GiB of the process in RAM after the unload, {before:.2} before"
    );
    assert!(after < before / 2.0, "the RAM did not come back: {log:#?}");
    assert!(took < 30.0, "the stop waited {took:.1} s: {log:#?}");

    // A damaged profile is ignored with a line that says so, and written anew.
    let mut damaged = std::fs::read(&written[0]).unwrap();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 0x5a;
    std::fs::write(&written[0], &damaged).unwrap();
    let (mut server, line) = start();
    assert!(line.contains("ignored: it is damaged"), "{line}");
    assert!(
        server
            .logged()
            .iter()
            .any(|line| line.contains("expert profile") && line.contains("written now")),
        "{:#?}",
        server.logged()
    );
    hash_table(&server);
    server.stop();
    assert_ne!(std::fs::read(&written[0]).unwrap(), damaged);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Flash-Next split by layers with `kv = q8`, which reads a prompt layer by layer, on two
/// devices without peer access (the server runs without `ARES_LIBCUDA`), as a tester's two
/// RTX 3060 run it. With no usage profile the start reads the warm-up text as one pass; a
/// prompt of about 1500 tokens read alone is a pass too, and the answer after it is about
/// light. Until 2026-11-30 the second device's wait for a pass's rows kept the first device's
/// experts from the store, and the warm-up's pass stood still for 30 s at every start, with
/// peer access or without: the model did not load (#122). This test does not catch that: it
/// passes on main too (the test profile and its smaller settings do not starve the lock; the
/// stall needed the release build with `--ram 16G --parallel 4 --context 131072`). It checks
/// the placement and its answers; `yielding.rs` guards the lock on the host.
#[test]
fn flash_next_reads_prompts_layer_by_layer_on_a_split_without_peer_access() {
    let Some(model) = flash_model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    if !devices.contains(',') {
        eprintln!("skipped: a split by layers needs two devices, ARES_TEST_DEVICES names one");
        return;
    }
    // No profile in the cache directory: the start reads the warm-up text.
    let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("flash-layer-pass");
    let _ = std::fs::remove_dir_all(&cache);
    std::fs::create_dir_all(&cache).unwrap();
    let ram = flash_ram();
    let mut command = ares();
    command
        .arg("--model")
        .arg(&model)
        .args(["--port", &port(6).to_string(), "--devices", &devices, "--split", "layer"])
        .args(["--kv", "q8", "--ram", &ram, "--chat-var", "enable_thinking=false"])
        .args(["--cache", cache.to_str().expect("a path in UTF-8"), "--drafters", "none"])
        // Without the driver library that has peer access, the devices hand their rows over
        // through page-locked host memory.
        .env_remove("ARES_LIBCUDA");
    let begun = Instant::now();
    let mut server = Server::start(command, SLOW);
    let log = server.logged().join("\n");
    for line in log.lines().filter(|l| l.contains("peer access") || l.contains("warm-up read")) {
        eprintln!("LOG {line}");
    }
    eprintln!("RES layer pass: listening after {:.1} s", begun.elapsed().as_secs_f64());
    // The stock driver gives some cards peer access: then the hand-over through host memory
    // this test is about does not run.
    if log.lines().any(|l| l.contains("link ") && l.contains(": peer access")) {
        eprintln!("skipped: the stock driver gives these devices peer access");
        server.stop();
        let _ = std::fs::remove_dir_all(&cache);
        return;
    }
    assert!(log.contains("no peer access"), "the links are described: {log}");
    assert!(log.contains("plan: layers 0.."), "the plan splits by layers: {log}");
    assert!(log.contains("layer by layer"), "prompts are read layer by layer: {log}");
    assert!(
        log.contains("reads a text of German, English and code")
            && log.contains("the warm-up took"),
        "the start read the warm-up text: {log}"
    );
    let client: &Client = &server;
    let ask = |question: &str| {
        let body = client.chat(question, json!({"max_tokens": 80, "temperature": 0}));
        client.post("/v1/chat/completions", &body)
    };
    let long = ask(&format!("{}\n{ENGLISH}", build_log(4, 75)));
    let text = answer(&long);
    let prompt = long.json()["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    eprintln!("RES layer pass: {prompt} prompt tokens, answer {text:?}");
    assert!(prompt > 1000, "a prompt wider than a step of the own rows: {prompt} tokens");
    assert!(mentions(&text, ENGLISH_WORDS), "an English answer about light: {text:?}");
    let text = answer(&ask(GERMAN));
    assert!(mentions(&text, GERMAN_WORDS), "a German answer about light after it: {text:?}");
    server.stop();
    let _ = std::fs::remove_dir_all(&cache);
}

/// About `lines` lines of a build log that differ by `seed`: some twenty tokens a line.
fn build_log(seed: u64, lines: u32) -> String {
    let words = ["error", "warning", "crate", "module", "linker", "test", "cache", "layer"];
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    (0..lines)
        .map(|i| {
            let word = words[next(words.len() as u64) as usize];
            format!(
                "{i:05} [{:06}] {word} in step {} of unit {}\n",
                next(1_000_000),
                next(97),
                next(31)
            )
        })
        .collect()
}

/// A tool list like a coding agent's: thirteen tools with their parameters.
fn agent_tools() -> serde_json::Value {
    let names = [
        "Bash",
        "Glob",
        "Grep",
        "Read",
        "Edit",
        "Write",
        "NotebookEdit",
        "WebFetch",
        "WebSearch",
        "TodoWrite",
        "Task",
        "BashOutput",
        "KillShell",
    ];
    let tools: Vec<serde_json::Value> = names
        .iter()
        .map(|name| {
            json!({"type": "function", "function": {
                "name": name,
                "description": format!("{name}: a tool of the agent, with a long description \
                    that says when to use it and when not to, as agents' tools have."),
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string", "description": "An absolute path."},
                    "pattern": {"type": "string", "description": "What to look for."},
                }, "required": ["path"]},
            }})
        })
        .collect();
    json!(tools)
}

/// Long prompts beside each other and again, with K and V beyond VRAM and a RAM limit
/// that the tier of experts fills (2026-11-25: two prompts that came 8 ms apart were
/// planned into one step wider than the parts' own rows, which the model refuses, and a
/// long prompt sent again was read again and found no room in the limit for its K and V
/// beyond VRAM: each took the model down). Two chat requests with long prompts, one with
/// an agent's tool list, sent at once, both answer; the same long prompt sent again comes
/// from the prompt cache (its pages in VRAM and beyond, and its last checkpoint) and
/// replays less than two pages; the server answers after all of it.
#[test]
fn flash_next_reads_long_prompts_together_and_again_beyond_vram() {
    let Some(model) = flash_model() else { return };
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let ram = flash_ram();
    let mut flags = vec![
        "--devices",
        &devices,
        "--ram",
        &ram,
        "--context",
        "262144",
        "--parallel",
        "4",
        "--chat-var",
        "enable_thinking=false",
    ];
    let mtp = std::env::var("ARES_TEST_FLASH_NEXT_MTP").ok();
    if let Some(block) = &mtp {
        flags.extend(["--drafters", block]);
    }
    let server = serve_model(&model, port(5), &flags, SLOW);
    let ask = |log: &str, tools: bool, max_tokens: u32| {
        let mut extra = json!({"max_tokens": max_tokens, "temperature": 0});
        if tools {
            extra["tools"] = agent_tools();
        }
        server.chat(&format!("{log}\nWhich unit failed most often?"), extra)
    };

    // Two at once: about 6000 tokens with the tools and 1500 without.
    let (long, short) = (ask(&build_log(1, 300), true, 16), ask(&build_log(2, 75), false, 16));
    let client: &Client = &server;
    let (a, b) = thread::scope(|s| {
        let a = s.spawn(|| client.post("/v1/chat/completions", &long));
        thread::sleep(Duration::from_millis(8));
        let b = s.spawn(|| client.post("/v1/chat/completions", &short));
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_eq!(a.status, 200, "{}", a.body);
    assert_eq!(b.status, 200, "{}", b.body);

    // About 30 000 tokens, twice: the second time from the cache.
    let body = ask(&build_log(3, 1500), true, 24);
    let first = server.post("/v1/chat/completions", &body);
    assert_eq!(first.status, 200, "{}", first.body);
    let replayed = server.metric("replayed_rows_total");
    let mut again = body.clone();
    again["max_tokens"] = json!(8);
    let second = server.post("/v1/chat/completions", &again);
    assert_eq!(second.status, 200, "{}", second.body);
    let replayed = server.metric("replayed_rows_total") - replayed;
    let usage = &second.json()["usage"];
    let prompt = usage["prompt_tokens"].as_u64().unwrap();
    let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    eprintln!(
        "RES flash again: {cached} of {prompt} prompt tokens from the cache, {replayed} rows replayed"
    );
    assert!(prompt > 20_000, "{usage}");
    assert!(cached + 256 >= prompt, "the same prompt came from the cache: {usage}");
    assert!(replayed < 256, "{replayed} rows replayed");

    let reply =
        server.post("/v1/chat/completions", &server.chat(ENGLISH, json!({"max_tokens": 8})));
    assert_eq!(reply.status, 200, "{}", reply.body);
    server.stop();
}
