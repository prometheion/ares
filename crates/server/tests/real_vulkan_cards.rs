//! The `ares` binary on Vulkan devices split by layers and under `--vram`: what the plan says and
//! what the driver counts for the server from outside, by NVML, the number `nvidia-smi` shows.
//!
//! Skipped unless `ARES_TEST_VULKAN=1` and the small model are set:
//!
//! ```text
//! ARES_TEST_VULKAN=1 ARES_TEST_QWEN35_0_8B=<Qwen3.5-0.8B Q4_K_M> \
//!   cargo test -p ares-server --test real_vulkan_cards -- --nocapture --test-threads=1
//! ```

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::json;

use common::process::{ares, port, serve_model};

mod common;

/// The small model, for the tests on Vulkan.
fn small() -> Option<PathBuf> {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
        return None;
    }
    let path = std::env::var_os("ARES_TEST_QWEN35_0_8B").map(PathBuf::from);
    if path.is_none() {
        eprintln!("skipped: set ARES_TEST_QWEN35_0_8B to a small qwen35 file");
    }
    path
}

/// What NVML counts process `pid` to hold on the Vulkan device of each number: `None` for a device
/// NVML does not know (another vendor's).
fn held_by(pid: u32) -> Vec<(u32, Option<u64>)> {
    let devices = ares_vulkan::devices().expect("the Vulkan loader");
    let of = |info: &ares_vulkan::DeviceInfo| {
        let pci = info.pci?;
        let (domain, bus, device) = (pci.domain, pci.bus, pci.device);
        let seen = ares_cuda::device_use(ares_cuda::PciAddress { domain, bus, device }).ok()?;
        Some(seen.others.iter().filter(|p| p.pid == pid).filter_map(|p| p.bytes).sum())
    };
    devices.iter().map(|info| (info.ordinal, of(info))).collect()
}

/// A cap below what the model's own context would take: the plan shortens the context, on one
/// device and on two split by layers, and at no moment looked at (after the load, while a long
/// prompt is read, after its reply) does the server hold more than the cap by the driver's count,
/// and on the fullest device it uses most of it. Split over two, the last device holds the head
/// and one block of attention, whose checkpoints are empty; the second request starts from the
/// prompt cache all the same.
#[test]
fn a_cap_holds_on_vulkan_by_what_the_driver_counts_from_outside() {
    const MIB: u64 = 1 << 20;
    let Some(model) = small() else { return };
    let devices = ares_vulkan::devices().expect("the Vulkan loader");
    let mut placements = vec![("0", vec!["--devices", "0"])];
    if devices.len() >= 2 {
        placements.push(("0,1", vec!["--devices", "0,1", "--split", "layer"]));
    }
    let prompt = "The cache keeps the newest pages of every sequence. ".repeat(300);
    for (n, (named, flags)) in placements.into_iter().enumerate() {
        let port = port(18400, n as u16);
        let mut all = vec!["--backend", "vulkan", "--vram", "1600M", "--drafters", "none"];
        all.extend(flags);
        let mut server = serve_model(&model, port, &all, Duration::from_secs(180));
        let pid = server.pid();
        let ended = AtomicBool::new(false);
        let (asked, most) = std::thread::scope(|scope| {
            // Looked at until the reply has come, and once after it.
            let watch = scope.spawn(|| {
                let mut most = vec![0u64; devices.len()];
                loop {
                    let last = ended.load(Ordering::Acquire);
                    for (ordinal, held) in held_by(pid) {
                        most[ordinal as usize] = most[ordinal as usize].max(held.unwrap_or(0));
                    }
                    if last {
                        return most;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
            let body = json!({"prompt": prompt, "max_tokens": 64, "temperature": 0});
            let asked = server.post("/v1/completions", &body);
            // The same again and more: it starts from the prompt cache's checkpoints.
            let more = format!("{prompt}And the oldest go first. ");
            let body = json!({"prompt": more, "max_tokens": 16, "temperature": 0});
            let again = server.post("/v1/completions", &body);
            assert_eq!(again.status, 200, "{}", again.body);
            let usage: serde_json::Value = serde_json::from_str(&again.body).expect("JSON");
            let cached = &usage["usage"]["prompt_tokens_details"]["cached_tokens"];
            assert!(cached.as_u64().is_some_and(|n| n > 1000), "from the cache: {}", again.body);
            ended.store(true, Ordering::Release);
            (asked, watch.join().expect("the watch"))
        });
        assert_eq!(asked.status, 200, "{}", asked.body);
        let log = server.logged().join("\n");
        let used: Vec<usize> = named.split(',').map(|d| d.parse().unwrap()).collect();
        for device in used {
            let line = log.lines().find(|line| {
                line.contains(&format!("device {device}: ")) && line.contains("a cap of 1.56 GiB")
            });
            assert!(line.is_some(), "device {device}: no line of its cap in {log}");
            let held = most[device];
            eprintln!(
                "RES devices {named}, device {device}: at most {} MiB of a cap of 1600 MiB by NVML",
                held / MIB
            );
            assert!(held <= 1600 * MIB, "device {device} holds {} MiB", held / MIB);
        }
        // The context is what the fullest device holds. A device NVML does not know has nothing
        // to compare with here.
        let fullest = most.iter().max().copied().unwrap_or(0);
        assert!(fullest == 0 || fullest >= 1000 * MIB, "only {} MiB", fullest / MIB);
        server.stop();
    }
}

/// A tensor split is refused by name on Vulkan, before the weights are read.
#[test]
fn a_tensor_split_is_refused_by_name_on_vulkan() {
    let Some(model) = small() else { return };
    let run = ares()
        .arg("--model")
        .arg(&model)
        .args(["--backend", "vulkan", "--split", "tensor", "--port", &port(18400, 3).to_string()])
        .output()
        .expect("the binary runs");
    let said = String::from_utf8_lossy(&run.stdout) + String::from_utf8_lossy(&run.stderr);
    assert!(!run.status.success(), "{said}");
    assert!(said.contains("tensor split is not built on Vulkan"), "{said}");
}
