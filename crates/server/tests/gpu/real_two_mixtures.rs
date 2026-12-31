//! Two mixtures of experts loaded at once in one process (#120's first step): router mode
//! loads the second beside the first, the tiers of experts of both are one pool, and requests
//! for both are answered with no load between them.
//!
//! Needs `ARES_TEST_CUDA=1`. By default the two models are made up (`qwen4exp::synthetic`,
//! at the kernels' sizes, with experts of different types, so slots of different sizes);
//! `ARES_TEST_QWEN4_35B` names a real file (Qwen4-35B-A3B) for the first, beside a made-up
//! second one. Both are loaded on the devices of `ARES_TEST_DEVICES` (default 0,1), under the
//! server's RAM limit `ARES_TEST_SERVER_RAM` (default 16G), which they share: neither names a
//! part of its own. `ARES_TEST_PORT` is the first port.
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test --release -p ares-server --test gpu real_two_mixtures -- --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::common::process::{Server, ares};
use ares_core::GgmlType;
use ares_model::qwen4exp::synthetic::{Shape, Synthetic, Types};
use serde_json::json;

/// How long anything may take before a test fails instead of hanging: the load of a large file
/// over a busy machine included.
const LIMIT: Duration = Duration::from_secs(600);

/// What the process holds of its own beside the engines' books of the RAM limit: the devices'
/// contexts, the heap, the threads' stacks.
const RAM_BESIDE: u64 = 3 << 30;

/// A made-up mixture at the kernels' sizes with a byte vocabulary the server's tokenizer reads.
fn made_up(seed: u64) -> Synthetic {
    let shape = Shape {
        n_embd: 256,
        mixer_rank: 32,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 128,
        rope_dim: 64,
        rope_sections: [11, 11, 10, 0],
        indexer_heads: 3,
        indexer_dim: 128,
        n_k_heads: 2,
        n_v_heads: 4,
        state_size: 128,
        n_expert: 48,
        n_expert_used: 3,
        expert_ff: 64,
        shared_ff: 64,
        ngram: None,
        n_vocab: 288,
        byte_vocab: true,
        ..Shape::small()
    };
    Synthetic { shape, seed, types: Types::Shipped, lazy_type: None }
}

fn write(dir: &Path, name: &str, model: &Synthetic, types: (GgmlType, GgmlType)) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, model.bytes_with_experts(types.0, types.1)).unwrap();
    path
}

/// What `/metrics` says `model` holds of all its devices now, in bytes.
fn vram_of(server: &Server, model: &str) -> u64 {
    let reply = server.get(&format!("/metrics?model={model}"));
    assert_eq!(reply.status, 200, "{model}: {}", reply.body);
    let gauge = |line: &str| line.strip_prefix("ares_vram_bytes{")?.split(' ').nth(1)?.parse().ok();
    let devices: Vec<u64> = reply.body.lines().filter_map(gauge).collect();
    assert!(!devices.is_empty(), "no gauge of VRAM: {}", reply.body);
    devices.iter().sum()
}

/// The bytes a line of the log says expert slots gave: `... gave 74 piece(s), 4.62 GiB, back ...`.
fn gave_bytes(line: &str) -> f64 {
    let mut words = line.split(" piece(s), ").nth(1).expect("the bytes given").split([' ', ',']);
    let number: f64 = words.next().and_then(|n| n.parse().ok()).expect("a number of bytes");
    let unit = match words.next() {
        Some("GiB") => 1u64 << 30,
        Some("MiB") => 1 << 20,
        other => panic!("a unit of bytes, not {other:?}: {line}"),
    };
    number * unit as f64
}

fn ask(server: &Server, model: &str) -> serde_json::Value {
    let body = json!({ "model": model, "prompt": "a b c d e f g h", "max_tokens": 12,
                       "temperature": 0, "cache_prompt": false });
    let reply = server.post("/v1/completions", &body);
    assert_eq!(reply.status, 200, "{model}: {}", reply.body);
    reply.json()
}

#[test]
fn two_mixtures_are_loaded_at_once_share_one_pool_and_answer_without_a_load_between() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run this test");
        return;
    }
    let dir = crate::common::scratch("two-mixtures");
    let devices = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0,1".to_owned());
    let limit = std::env::var("ARES_TEST_SERVER_RAM").unwrap_or_else(|_| "16G".to_owned());
    let second = write(&dir, "b.gguf", &made_up(2), (GgmlType::Q8_0, GgmlType::Q8_0));
    let first = match std::env::var_os("ARES_TEST_QWEN4_35B") {
        Some(path) => PathBuf::from(path),
        None => write(&dir, "a.gguf", &made_up(1), (GgmlType::IQ2_S, GgmlType::Q2_0)),
    };
    // The first drafts with nothing: a real file's first load tries its drafters' forms, which
    // is up to four loads more.
    let ini = dir.join("models.ini");
    std::fs::write(
        &ini,
        format!(
            "[*]\ndevices = {devices}\ncontext = 8192\nparallel = 1\nram = {limit}\n\n\
             [first]\nmodel = {}\ndrafters = none\n\n\
             [second]\nmodel = {}\n",
            first.display(),
            second.display()
        ),
    )
    .unwrap();
    let port = crate::common::process::port(18996, 0);
    let mut command = ares();
    command.arg("--models-preset").arg(&ini).args(["--port", &port.to_string()]);
    command.env("XDG_CACHE_HOME", dir.join("cache"));
    let mut server = Server::start(command, LIMIT);

    // The first, then the second beside it: nothing is unloaded for it.
    let a = ask(&server, "first");
    assert_eq!(server.state("first"), "loaded");
    // The watch over the devices' memory looks every 50 ms: let it see the first model's expert
    // slots before the second load plans its room against them.
    std::thread::sleep(Duration::from_millis(100));
    let alone = vram_of(&server, "first");
    let b = ask(&server, "second");
    assert_eq!(server.state("first"), "loaded", "the second was loaded beside the first");
    assert_eq!(server.state("second"), "loaded");
    let beside = vram_of(&server, "first");
    eprintln!(
        "RES the first holds {} MiB of VRAM alone and {} MiB beside the second, which holds {} MiB",
        alone >> 20,
        beside >> 20,
        vram_of(&server, "second") >> 20
    );
    // Both answer, in turn, with no load between them, and cold the same as before.
    for _ in 0..3 {
        assert_eq!(ask(&server, "first")["choices"][0]["text"], a["choices"][0]["text"]);
        assert_eq!(ask(&server, "second")["choices"][0]["text"], b["choices"][0]["text"]);
    }
    let log = server.logged().to_vec();
    let loads = log.iter().filter(|l| l.contains("the engine started in ")).count();
    for line in log.iter().filter(|l| {
        ["expert pool", "the engine started in ", "gave ", "limit of"].iter().any(|n| l.contains(n))
    }) {
        eprintln!("RES {}", line.split("INFO").last().unwrap_or(line).trim());
    }
    assert_eq!(loads, 2, "one load each, and none between the requests");
    assert!(log.iter().any(|l| l.contains("expert pool: second joins")), "{log:?}");
    assert!(log.iter().any(|l| l.contains("2 models share the pool")), "{log:?}");
    // The second load was planned against what the first holds: the first's tiers gave room
    // on the load's devices, and only there.
    let gave: Vec<&String> =
        log.iter().filter(|l| l.contains("tiers of experts of the loaded models gave")).collect();
    assert!(!gave.is_empty(), "the first's tiers made no room: {log:?}");
    for line in &gave {
        assert!(
            devices.split(',').any(|d| line.contains(&format!(" of CUDA{} ", d.trim()))),
            "{line}"
        );
    }
    // The gauge of the first follows what its expert slots gave to the second (#312): it falls, and
    // by no more than the log says slots gave, to the rounding of its figures (up to 5 MiB a line).
    // It is no equality: they give some before the load asks for room, and take some back as soon
    // as the second is loaded. Made-up models leave room for both, and nothing is given.
    let slots: Vec<&String> = log.iter().filter(|l| l.contains("the expert slots gave ")).collect();
    let given: f64 = slots.iter().map(|line| gave_bytes(line)).sum();
    let fell = alone as f64 - beside as f64;
    let rounding = (5 << 20) as f64 * slots.len() as f64;
    let follows =
        if slots.is_empty() { fell == 0.0 } else { fell > 0.0 && fell <= given + rounding };
    assert!(
        follows,
        "the gauge fell by {fell} bytes ({alone} alone, {beside} beside the second), the log \
         says the slots gave {given}"
    );
    // The two share one RAM limit: what the process holds of its own (not the pages of the
    // model files) stays below it, with room for the devices' contexts and the heap.
    let status = std::fs::read_to_string(format!("/proc/{}/status", server.pid())).unwrap();
    let field = |name: &str| -> u64 {
        let line = status.lines().find(|l| l.starts_with(name));
        let kib = line.and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok());
        kib.unwrap_or(0) << 10
    };
    let own = field("RssAnon:") + field("RssShmem:");
    if let Some(gib) = limit.strip_suffix('G').and_then(|g| g.parse::<u64>().ok()) {
        eprintln!("RES the process holds {} MiB of its own, the limit is {gib} GiB", own >> 20);
        assert!(own <= (gib << 30) + RAM_BESIDE, "{} MiB above a limit of {gib} GiB", own >> 20);
    }
    assert_eq!(server.state("first"), "loaded");
    assert_eq!(server.state("second"), "loaded");
}
