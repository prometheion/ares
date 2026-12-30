//! Router mode on real devices: `ares --models-preset` loads models when
//! requests name them, keeps those loaded that fit side by side, unloads one
//! for another that needs its room and one that was idle for its time, and
//! gives the memory back, by what the devices report.
//!
//! Needs `ARES_TEST_CUDA=1`; the small model is the synthetic `qwen35` file.
//! `ARES_TEST_DEVICE` names the device of the small models (default 0) and
//! `ARES_TEST_PORT` the first of the ports on
//! 127.0.0.1 the tests listen on (default 18980). The test that replaces a
//! model needs two devices, `ARES_TEST_QWEN38_27B` (a file both devices
//! hold together and one alone does not, Qwen3.8-27B Q4_K_S) and
//! `ARES_TEST_QWEN38_27B_IQ2` (a file one device holds that leaves the two
//! too little room for the other, Qwen3.8-27B IQ2_XXS).
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test --release -p ares-server --test gpu real_router -- --test-threads=1 --nocapture
//! ```
//!
//! The times of the loads and unloads are printed, as the server's log has
//! them. Time here is the machine's: the binary has no other clock, so the
//! idle time is a few seconds and the tests wait for a state, not for a
//! duration (`tests/models/models.rs` has the state machine on a clock it sets).

use std::path::Path;
use std::time::Duration;

use crate::common::process::{Server, ares, drafters_of};
use crate::common::scratch;
use crate::common::socket::Reply;
use crate::common::{model_file, small_model_file, test_device};
use ares_cuda::{Device, Wait};
use serde_json::json;

/// How long anything may take before a test fails instead of hanging: the
/// load of the large file over a busy machine included.
const LIMIT: Duration = Duration::from_secs(300);

/// What a device may report differently before and after for reasons that
/// are not a model: the granularity of its allocations.
const SLACK: u64 = 48 << 20;

fn port(offset: u16) -> u16 {
    crate::common::process::port(18980, offset)
}

/// Free memory of a device as its driver reports it, to every process alike.
fn free(device: &Device) -> u64 {
    device.mem_info().expect("the device reports its memory").free
}

/// `ares` over the preset file `ini`, started on `port`.
fn serve(ini: &Path, port: u16) -> Server {
    let mut command = ares();
    command.arg("--models-preset").arg(ini).args(["--port", &port.to_string()]);
    Server::start(command, LIMIT)
}

/// The keys of a preset's section for the file `model`, with the drafters the tests name for it.
fn section(model: &Path) -> String {
    let drafters = drafters_of(model).map(|named| format!("\ndrafters = {named}"));
    format!("model = {}{}", model.display(), drafters.unwrap_or_default())
}

/// A short completion by `model`, which is loaded for it if it is not.
fn complete(server: &Server, model: &str) -> Reply {
    let body = json!({ "model": model, "prompt": "The capital of France is", "max_tokens": 8 });
    server.post("/v1/completions", &body)
}

/// Prints the lines of the log that say how long loads and unloads took.
fn print_times(what: &str, log: &[String]) {
    for line in log {
        let said = ["the engine started in ", "the engine has stopped in ", "released of the "];
        if said.iter().any(|needle| line.contains(needle)) {
            eprintln!("{what}: {}", line.split("INFO").last().unwrap_or(line).trim());
        }
    }
}

#[test]
fn two_small_models_share_a_card_and_an_idle_one_gives_its_memory_back() {
    let Some(small) = small_model_file() else { return };
    let ordinal = test_device();
    let dir = scratch("router-small");
    let garbage = dir.join("garbage.gguf");
    std::fs::write(&garbage, b"this is not a model file at all").unwrap();
    let ini = dir.join("models.ini");
    let text = format!(
        "[*]\ndevices = {ordinal}\ncontext = 8192\nram = 4G\n\n\
         [stays]\nmodel = {small}\naliases = first\nram = 1G\n\n\
         [idles]\nmodel = {small}\nram = 1G\nidle-unload = 3\n\n\
         [broken]\nmodel = {garbage}\n",
        small = small.display(),
        garbage = garbage.display(),
    );
    std::fs::write(&ini, text).unwrap();

    let device = Device::open(ordinal, Wait::Block).expect("the test device opens");
    let before = free(&device);
    let mut server = serve(&ini, port(0));
    let all = |state: &str| -> Vec<(String, String)> {
        ["stays", "idles", "broken"].iter().map(|id| ((*id).to_owned(), state.to_owned())).collect()
    };
    assert_eq!(server.states(), all("unloaded"));
    assert!(free(&device) + SLACK > before, "a server that has loaded nothing holds no device");

    // The first request loads its model, by an alias.
    let reply = complete(&server, "first");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.json()["model"], "stays");
    assert_eq!(server.state("stays"), "loaded");
    assert_eq!(server.state("idles"), "unloaded");
    let with_one = free(&device);
    assert!(with_one + SLACK < before, "the model is on the device");

    // The second model fits next to it: both are loaded, on one card.
    let reply = complete(&server, "idles");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(server.state("stays"), "loaded", "nothing made way: there was room");
    assert_eq!(server.state("idles"), "loaded");
    let with_two = free(&device);
    assert!(with_two + SLACK < with_one, "the second model is on the device as well");
    let resident_two = server.resident();

    // A model whose file is not one fails, says why, and leaves the others serving.
    let reply = complete(&server, "broken");
    assert_eq!(reply.status, 503, "{}", reply.body);
    let error = reply.json();
    assert_eq!(error["error"]["code"], "model_load_failed");
    assert!(error["error"]["message"].as_str().unwrap().contains("not a GGUF file"), "{error}");
    let list = server.get("/v1/models").json();
    assert_eq!(list["data"][2]["status"]["value"], "failed");
    assert!(list["data"][2]["status"]["reason"].as_str().unwrap().contains("not a GGUF file"));
    assert_eq!(complete(&server, "stays").status, 200);

    // The idle one is unloaded after its time, and what it held is back.
    server.until("idles", "unloaded");
    assert_eq!(server.state("stays"), "loaded");
    let after_idle = free(&device);
    assert!(
        after_idle.abs_diff(with_one) < SLACK,
        "the device has free what it had with one model: {after_idle} against {with_one} \
         ({with_two} with two)"
    );
    let resident_one = server.resident();
    assert!(
        resident_one < resident_two,
        "the process holds less RAM: {resident_one} against {resident_two}"
    );
    let log = server.logged().join("\n");
    assert!(log.contains("unloading (idle for"), "{log}");
    assert!(!log.contains("did not come back"), "{log}");

    // The next request loads it again.
    let reply = complete(&server, "idles");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(server.state("idles"), "loaded");

    // The endpoint unloads the other one, which says so in the events' words.
    let reply = server.post("/models/unload", &json!({"model": "stays"}));
    assert_eq!((reply.status, reply.body.as_str()), (200, r#"{"success":true}"#));
    server.until("stays", "unloaded");
    let reply = server.post("/models/load", &json!({"model": "stays"}));
    assert_eq!(reply.status, 200);
    server.until("stays", "loaded");

    // A clean stop unloads everything.
    let log = server.stop();
    print_times("small", &log);
    let released = log.iter().filter(|line| line.contains("threads joined, devices released"));
    assert!(released.count() >= 4, "every load was unloaded: {log:#?}");
    let after = free(&device);
    assert!(after.abs_diff(before) < SLACK, "everything is back: {after} against {before}");
}

#[test]
fn a_model_that_needs_both_cards_takes_the_place_of_an_idle_one() {
    let Some(large) = model_file("ARES_TEST_QWEN38_27B", "a qwen35 file that needs two devices")
    else {
        return;
    };
    let Some(medium) =
        model_file("ARES_TEST_QWEN38_27B_IQ2", "a qwen35 file that fills most of one device")
    else {
        return;
    };
    if ares_cuda::devices().map_or(0, |devices| devices.len()) < 2 {
        eprintln!("skipped: needs two devices");
        return;
    }
    let ini = scratch("router-replace").join("models.ini");
    // The first is held to one device; the second takes what it needs.
    let text = format!(
        "[one-card]\n{}\ndevices = 0\ncontext = 8192\n\n[both-cards]\n{}\n",
        section(&medium),
        section(&large)
    );
    std::fs::write(&ini, text).unwrap();
    let devices = [0, 1].map(|ordinal| Device::open(ordinal, Wait::Block).expect("a device"));
    let before = devices.each_ref().map(free);
    let mut server = serve(&ini, port(1));

    let reply = complete(&server, "one-card");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(server.state("one-card"), "loaded");
    let with_one = devices.each_ref().map(free);
    assert!(with_one[0] + SLACK < before[0], "the first model is on device 0");
    assert!(with_one[1] + SLACK > before[1], "and not on device 1");

    // The second does not fit next to it, and the first is idle: it makes way.
    let reply = complete(&server, "both-cards");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(server.state("one-card"), "unloaded");
    assert_eq!(server.state("both-cards"), "loaded");
    let with_both = devices.each_ref().map(free);
    assert!(with_both[1] + SLACK < before[1], "the second model is on device 1 as well");
    let log = server.logged().join("\n");
    assert!(log.contains("unloading (to make room for both-cards)"), "{log}");
    assert!(!log.contains("did not come back"), "{log}");

    // And the other way round: the first comes back when a request names it.
    let reply = complete(&server, "one-card");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(server.state("one-card"), "loaded");
    assert_eq!(server.state("both-cards"), "unloaded");
    let again = devices.each_ref().map(free);
    assert!(again[1] + SLACK > before[1], "device 1 is free again: {again:?} against {before:?}");

    let log = server.stop();
    print_times("27B", &log);
    let after = devices.each_ref().map(free);
    for (after, before) in after.iter().zip(before) {
        assert!(after.abs_diff(before) < SLACK, "everything is back: {after} against {before}");
    }
}

/// A mixture of experts in router mode (each one named: Qwen3.8-Flash-Next,
/// `ARES_TEST_FLASH_NEXT`, the first part of its file, and Qwen4-35B-A3B,
/// `ARES_TEST_QWEN4_35B`, the first part of its split file): loaded, unloaded
/// and loaded again in one process, then made to give way to the 27B (both
/// need both cards) and loaded once more. Every load locks the tier of experts
/// in a new range of addresses, often where the last one was: a lock that
/// outlived its model would make the next load fail (`cuMemHostRegister`).
/// Needs `ARES_TEST_QWEN38_27B` and two devices; `ARES_TEST_FLASH_RAM` is the
/// limit of the mixture's RAM (default `8G`).
#[test]
fn a_mixture_is_loaded_again_after_an_unload_and_after_the_27b() {
    let mixtures: Vec<_> = [
        ("Flash-Next", "ARES_TEST_FLASH_NEXT", "the first part of Flash-Next"),
        ("Qwen4-35B-A3B", "ARES_TEST_QWEN4_35B", "the first part of Qwen4-35B-A3B"),
    ]
    .into_iter()
    .filter_map(|(tag, variable, what)| Some((tag, model_file(variable, what)?)))
    .collect();
    let Some(large) = model_file("ARES_TEST_QWEN38_27B", "a qwen35 file that needs two devices")
    else {
        return;
    };
    if ares_cuda::devices().map_or(0, |devices| devices.len()) < 2 {
        eprintln!("skipped: needs two devices");
        return;
    }
    for (offset, (tag, mixture)) in (2..).zip(mixtures) {
        mixture_is_loaded_again(tag, &mixture, &large, offset);
    }
}

fn mixture_is_loaded_again(tag: &str, mixture: &Path, large: &Path, at: u16) {
    let ram = std::env::var("ARES_TEST_FLASH_RAM").unwrap_or_else(|_| "8G".to_owned());
    let ini = scratch(&format!("router-{tag}")).join("models.ini");
    let text = format!(
        "[*]\ndevices = 0,1\ncontext = 8192\n\n[mixture]\n{}\nram = {ram}\n\n\
         [both-cards]\n{}\n",
        section(mixture),
        section(large)
    );
    std::fs::write(&ini, text).unwrap();
    let mut server = serve(&ini, port(at));
    let resident_before = server.resident();
    let answer = |server: &Server, model: &str| {
        let reply = complete(server, model);
        assert_eq!(reply.status, 200, "{model}: {}", reply.body);
        assert_eq!(server.state(model), "loaded");
    };

    answer(&server, "mixture");
    let resident_loaded = server.resident();
    let reply = server.post("/models/unload", &json!({"model": "mixture"}));
    assert_eq!(reply.status, 200, "{}", reply.body);
    server.until("mixture", "unloaded");
    let resident_unloaded = server.resident();
    eprintln!(
        "RES {tag} resident: {} MiB before, {} with the model, {} after its unload",
        resident_before >> 20,
        resident_loaded >> 20,
        resident_unloaded >> 20
    );
    assert!(resident_unloaded < resident_loaded, "the unload gave the tier back");
    answer(&server, "mixture");

    // The 27B does not fit next to it: the mixture makes way, and comes back.
    answer(&server, "both-cards");
    assert_eq!(server.state("mixture"), "unloaded");
    answer(&server, "mixture");
    assert_eq!(server.state("both-cards"), "unloaded");

    let log = server.stop();
    print_times(&format!("router {tag}"), &log);
    let text = log.join("\n");
    assert!(!text.contains("cuMemHostRegister"), "no lock of the tier failed: {text}");
    assert!(!text.contains("did not come back"), "{text}");
    let loads = log.iter().filter(|line| line.contains("threads joined, devices released"));
    assert!(loads.count() >= 4, "every load was unloaded: {log:#?}");
}
