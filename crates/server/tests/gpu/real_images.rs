//! The `ares` binary serving the 27B with its projector (`--mmproj`) on CUDA and on Vulkan
//! (#450): the model reads an image in a chat, and the answer on Vulkan is the one on CUDA up to
//! a near tie, since the two towers make the same roundings in another order
//! (`ares-model`, `tests/qwen3vl_device.rs`, holds their rows to the exact reference and to each
//! other). The 35B's image test on both backends is in `real_qwen4.rs`. Muse Glimmer 1.5 30B
//! reads the same picture through its own projector (`muse-glimmer-1.5`, #428), on both
//! backends too, and Mistral 5 Nano through its pixtral projector.
//!
//! Needs `ARES_TEST_QWEN38_27B_IQ2` (Qwen3.8-27B in IQ2_XXS, which fits one card with the tower)
//! and `ARES_TEST_QWEN3VL_27B` (its projector, `mmproj-F16.gguf`); for Glimmer
//! `ARES_TEST_MUSE_IQ2` (`Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf`, which fits one card) and
//! `ARES_TEST_MUSE_MMPROJ` (`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`); for Mistral 5 Nano
//! `ARES_TEST_MISTRAL5_NANO` and `ARES_TEST_MISTRAL5_MMPROJ` (`mmproj-BF16.gguf`); and
//! `ARES_TEST_CUDA=1` and/or `ARES_TEST_VULKAN=1` for the backends to run; `ARES_TEST_DEVICE`
//! names the device (default 0) and `ARES_TEST_PORT` the first of the ports on 127.0.0.1 the
//! tests listen on (default 18971).
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_VULKAN=1 ARES_TEST_QWEN38_27B_IQ2=Qwen3.8-27B-UD-IQ2_XXS.gguf \
//!     ARES_TEST_QWEN3VL_27B=mmproj-F16.gguf \
//!     cargo test -p ares-server --test gpu real_images -- --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::common::process::{same_up_to_a_near_tie, serve_model};
use serde_json::json;

/// How long a load may take.
const SLOW: Duration = Duration::from_secs(300);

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

/// A PNG of 448 x 336 pixels: a red circle on the left and a blue square on the right, on white.
fn shapes() -> Vec<u8> {
    let picture = image::RgbImage::from_fn(448, 336, |x, y| {
        let (dx, dy) = (f64::from(x) - 112.0, f64::from(y) - 168.0);
        if dx * dx + dy * dy < 80.0 * 80.0 {
            image::Rgb([220, 20, 20])
        } else if (256..=400).contains(&x) && (96..=240).contains(&y) {
            image::Rgb([20, 40, 220])
        } else {
            image::Rgb([255, 255, 255])
        }
    });
    let mut bytes = std::io::Cursor::new(Vec::new());
    picture.write_to(&mut bytes, image::ImageFormat::Png).expect("a PNG");
    bytes.into_inner()
}

/// The model and projector files the two variables name.
fn files(model: &str, projector: &str) -> Option<(PathBuf, PathBuf)> {
    let (m, p) = (std::env::var_os(model), std::env::var_os(projector));
    if m.is_none() || p.is_none() {
        eprintln!("skipped: set {model} and {projector}");
    }
    Some((PathBuf::from(m?), PathBuf::from(p?)))
}

/// How a model is asked: the variable of its template that keeps the answer short, how many
/// tokens it may write, and whether its tower's weights fit one card beside it.
#[derive(Clone, Copy)]
struct Asking {
    chat_var: &'static str,
    max_tokens: u32,
    vram: bool,
}

/// Qwen's models without their thinking.
const QWEN: Asking = Asking { chat_var: "enable_thinking=false", max_tokens: 60, vram: true };

/// The answers to two questions about the picture on a backend (`--backend`, `None` for the
/// default), with the prompt's tokens and the log of the load.
fn answers(
    model: &Path,
    projector: &Path,
    asking: Asking,
    backend: Option<&str>,
    home: &str,
    port: u16,
) -> (Vec<String>, String) {
    let device = crate::common::test_device().to_string();
    let projector = projector.display().to_string();
    let mut flags = vec!["--devices", &device, "--context", "8192"];
    if let Some(backend) = backend {
        flags.extend(["--backend", backend]);
    }
    flags.extend(["--mmproj", &projector, "--mmproj-weights", home]);
    flags.extend(["--chat-var", asking.chat_var]);
    let mut server = serve_model(model, port, &flags, SLOW);
    let log = server.logged().join("\n");
    let url = data_url("image/png", &shapes());
    let ask = |question: &str| {
        let body = json!({
            "model": server.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": question}]}],
            "max_tokens": asking.max_tokens, "temperature": 0,
        });
        let reply = server.post("/v1/chat/completions", &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let tokens = reply.json()["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        assert!(tokens > 100, "the image counts in the prompt: {tokens}");
        reply.json()["choices"][0]["message"]["content"].as_str().expect("a text").to_owned()
    };
    let text = vec![
        ask("Which shapes do you see in this image, and which colours do they have?"),
        ask("Welche Formen siehst du auf dem Bild, und welche Farben haben sie?"),
    ];
    server.stop();
    (text, log)
}

/// The 27B reads an image on every backend that is enabled, with its tower's weights in RAM
/// (the default) and in VRAM; the answers of Vulkan are CUDA's up to a near tie, and name what
/// is on the picture.
#[test]
fn the_27b_reads_an_image_on_cuda_and_on_vulkan() {
    let Some((model, projector)) = files("ARES_TEST_QWEN38_27B_IQ2", "ARES_TEST_QWEN3VL_27B")
    else {
        return;
    };
    reads_the_picture(&model, &projector, QWEN, 0);
}

/// Muse Glimmer reads the picture through its own projector as the 27B does through Qwen's, at
/// the least reasoning its template has.
#[test]
fn muse_glimmer_reads_an_image_on_cuda_and_on_vulkan() {
    let Some((model, projector)) = files("ARES_TEST_MUSE_IQ2", "ARES_TEST_MUSE_MMPROJ") else {
        return;
    };
    // The 30B's 10 GiB and its tower's 1.75 GiB in VRAM leave no room for a context on one card
    // of 12 GiB, so the tower runs from RAM only here; the VRAM home gives the rows of the RAM
    // home bit for bit (`muse_glimmer_vision_device` in ares-model).
    let asking = Asking { chat_var: "reasoning_effort=low", max_tokens: 400, vram: false };
    reads_the_picture(&model, &projector, asking, 3);
}

/// Mistral 5 Nano reads the picture through its pixtral projector, at the least reasoning its
/// template has. Its tower's weights stay in RAM, the default: in VRAM their 3.14 GiB would take
/// the place of experts, which changes no bit of the rows (`nemochonk_vision_device` in
/// ares-model) but where the experts of a step are computed.
#[test]
fn mistral_5_nano_reads_an_image_on_cuda_and_on_vulkan() {
    let Some((model, projector)) = files("ARES_TEST_MISTRAL5_NANO", "ARES_TEST_MISTRAL5_MMPROJ")
    else {
        return;
    };
    let asking = Asking { chat_var: "reasoning_effort=low", max_tokens: 400, vram: false };
    reads_the_picture(&model, &projector, asking, 6);
}

/// The model reads the picture on every backend that is enabled, the tower's weights in RAM
/// (the default) and, where they fit beside the model, in VRAM; the answers of Vulkan are
/// CUDA's up to a near tie, and name what is on it. `ports` is the first offset of the ports it
/// listens on (three are taken).
fn reads_the_picture(model: &Path, projector: &Path, asking: Asking, ports: u16) {
    let (cuda, vulkan) = (
        std::env::var_os("ARES_TEST_CUDA").is_some(),
        std::env::var_os("ARES_TEST_VULKAN").is_some(),
    );
    if !cuda && !vulkan {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and/or ARES_TEST_VULKAN=1");
        return;
    }
    let mut offset = ports;
    let mut run = |backend: Option<&str>, home: &str| {
        offset += 1;
        let port = crate::common::process::port(18971, offset);
        let (text, log) = answers(model, projector, asking, backend, home, port);
        let name = backend.unwrap_or("cuda");
        eprintln!("RES {name}, tower weights in {home}: {text:?}");
        let tower = log.lines().find(|l| l.contains("the projector's tower on")).unwrap_or("");
        eprintln!("RES {name}: {tower}");
        assert!(tower.contains(&name.replace("cuda", "CUDA").replace("vulkan", "Vulkan")), "{log}");
        // The kernel the attention runs on, which on Vulkan the load measured, is in the log of
        // the device that runs the tower.
        let attention = log
            .lines()
            .find(|l| l.contains("the image tower: the attention runs on"))
            .unwrap_or("");
        eprintln!("RES {name}: {attention}");
        let kernels: &[&str] = match name {
            "vulkan" => &["on cooperative matrices (measured at load", "on tiles in shared memory"],
            _ => &["on tensor cores"],
        };
        assert!(
            kernels.iter().any(|kernel| attention.contains(kernel)),
            "the log names the attention's kernel: {log}"
        );
        text
    };
    let on_cuda = cuda.then(|| run(None, "ram"));
    let on_vulkan = vulkan.then(|| run(Some("vulkan"), "ram"));
    let in_vram = (vulkan && asking.vram).then(|| run(Some("vulkan"), "vram"));
    for text in on_cuda.iter().chain(&on_vulkan).chain(&in_vram) {
        let lower = text[0].to_lowercase();
        assert!(lower.contains("circle") && lower.contains("square"), "{text:?}");
        assert!(lower.contains("red") && lower.contains("blue"), "{text:?}");
        let german = text[1].to_lowercase();
        assert!(german.contains("kreis") && german.contains("quadrat"), "{text:?}");
    }
    if let (Some(cuda), Some(vulkan)) = (&on_cuda, &on_vulkan) {
        for (c, v) in cuda.iter().zip(vulkan) {
            same_up_to_a_near_tie("the answer on Vulkan against CUDA's", v, c, 20);
        }
    }
    // The tower's weights in VRAM or RAM change no bit of the rows.
    if let (Some(ram), Some(vram)) = (&on_vulkan, &in_vram) {
        assert_eq!(ram, vram, "the two homes of the weights answer alike");
    }
}

/// A decision about the picture chooses what the greedy chat reply to the same
/// rendered question starts with, for the two questions of the chat test.
#[test]
fn the_27b_decides_a_picture_as_its_greedy_chat_reply_does() {
    let Some((model, projector)) = files("ARES_TEST_QWEN38_27B_IQ2", "ARES_TEST_QWEN3VL_27B")
    else {
        return;
    };
    let (cuda, vulkan) = (
        std::env::var_os("ARES_TEST_CUDA").is_some(),
        std::env::var_os("ARES_TEST_VULKAN").is_some(),
    );
    if !cuda && !vulkan {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and/or ARES_TEST_VULKAN=1");
        return;
    }
    let device = crate::common::test_device().to_string();
    let projector = projector.display().to_string();
    let flags = [
        "--devices",
        &device,
        "--context",
        "8192",
        "--mmproj",
        &projector,
        "--mmproj-weights",
        "ram",
        "--chat-var",
        QWEN.chat_var,
    ];
    let port = crate::common::process::port(18971, 9);
    let server = serve_model(&model, port, &flags, SLOW);
    let url = data_url("image/png", &shapes());
    // The criteria of the wire are a JSON object written sorted by key: the
    // options, sorted, are the labels A and B of the rendered question.
    let mut options = [
        ("red_circle_and_blue_square", "a red circle on the left and a blue square on the right"),
        ("green_triangle_and_yellow_star", "a green triangle and a yellow star"),
    ];
    options.sort_by_key(|(key, _)| *key);
    let letter = |key: &str| if key == options[0].0 { "A" } else { "B" };
    let mut criteria = serde_json::Map::new();
    for (key, description) in options {
        criteria.insert(key.to_owned(), json!(description));
    }
    let questions = [
        "Which shapes do you see in this image, and which colours do they have?",
        "Welche Formen siehst du auf dem Bild, und welche Farben haben sie?",
    ];
    for question in questions {
        let rendered = format!(
            "Question: {question}\nA: {} - {}\nB: {} - {}\nAnswer with the letter of one option \
             only.",
            options[0].0, options[0].1, options[1].0, options[1].1
        );
        let user = format!("\n\n{rendered}");
        let chat = json!({
            "model": server.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": user},
            ]}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": true,
            "top_logprobs": 1,
        });
        let reply = server.post("/v1/chat/completions", &chat);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let value = reply.json();
        let token = value["choices"][0]["logprobs"]["content"][0]["token"]
            .as_str()
            .unwrap_or_else(|| panic!("a token: {value}"))
            .trim()
            .to_owned();
        let decision = server.post(
            "/v1/systemone",
            &json!({
                "model": server.model,
                "state": "",
                "images": [url],
                "questions": {"shape": {
                    "type": "choice",
                    "instructions": question,
                    "criteria": criteria,
                }},
            }),
        );
        assert_eq!(decision.status, 200, "{}", decision.body);
        let answer = decision.json();
        let choice = answer["answers"]["shape"]["choice"].as_str().unwrap_or_default();
        eprintln!("RES decision for {question:?}: {choice:?}; greedy chat starts with {token:?}");
        assert_eq!(choice, "red_circle_and_blue_square", "{answer}");
        assert_eq!(token, letter(choice), "{answer}");
    }
    server.stop();
}
