//! Runs a `deepseek41` model through the CPU reference, optionally generating
//! greedy tokens, and prints the token ids and decoded text. This is the
//! Phase 1 oracle runner for comparing with Maya or llama.cpp.
//!
//! ```sh
//! cargo run --release -p ares-model --example ds4_run -- \
//!   --model model-00001-of-00005.gguf --ids 0,128803,1290 --generate 16
//! ```

use std::io::Write;
use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_tokenizer::{ChatOptions, EncodeOptions, Message, Tokenizer};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut ids: Option<Vec<u32>> = None;
    let mut text: Option<String> = None;
    let mut chat = false;
    let mut generate = 16usize;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut logits_file: Option<PathBuf> = None;
    let mut residuals_dir: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| panic!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model"))),
            "--ids" => {
                ids = Some(
                    value("--ids")
                        .split(',')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| s.trim().parse::<u32>().expect("token id"))
                        .collect(),
                )
            }
            "--text" => text = Some(value("--text")),
            "--chat" => chat = true,
            "--generate" => generate = value("--generate").parse().expect("generate count"),
            "--threads" => threads = value("--threads").parse().expect("threads"),
            "--logits" => logits_file = Some(PathBuf::from(value("--logits"))),
            "--residuals-dir" => residuals_dir = Some(PathBuf::from(value("--residuals-dir"))),
            other => panic!("unknown option {other}"),
        }
    }
    let model = model.expect("--model is required");
    let gguf = Gguf::open(&model).unwrap_or_else(|e| panic!("{}: {e}", model.display()));
    let config = Config::from_gguf(&gguf).expect("configuration");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights)
        .threads(threads.max(1))
        .keep_residual(residuals_dir.is_some());

    let tokenizer = Tokenizer::from_gguf(&gguf).ok();
    let prompt_ids = if let Some(ids) = ids {
        ids
    } else if chat {
        let tokenizer = tokenizer.as_ref().expect("a tokenizer in the model file");
        let text = text.expect("--text is required with --chat");
        let prompt = tokenizer
            .render_chat(&[Message::new("user", text)], &[], &ChatOptions::default())
            .expect("render chat");
        tokenizer
            .encode(prompt.as_bytes(), EncodeOptions { add_special: true, parse_special: true })
    } else if let Some(text) = text {
        let tokenizer = tokenizer.as_ref().expect("a tokenizer in the model file");
        tokenizer.encode(text.as_bytes(), EncodeOptions { add_special: false, parse_special: true })
    } else {
        panic!("one of --ids, --text or --chat is required");
    };
    eprintln!("prompt tokens: {}", prompt_ids.len());
    println!("prompt: {}", prompt_ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));

    let mut state = SequenceState::new(&config);
    let window = reference.forward(&mut state, &prompt_ids, LogitRows::Last).expect("prompt");
    if let Some(dir) = &residuals_dir {
        std::fs::create_dir_all(dir).expect("residuals dir");
        for (layer, values) in window.residuals.iter().enumerate().take(config.n_layer) {
            let r = values.as_slice();
            let mut bytes = Vec::with_capacity(r.len() * 4);
            for v in r {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join(format!("layer.{layer}.f32")), bytes).expect("write residual");
        }
    }
    let mut logits = window.logits_of(window.rows() - 1).expect("last logits").to_vec();
    if let Some(path) = &logits_file {
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for value in &logits {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    let eos = tokenizer.as_ref().and_then(|t| t.special_tokens().eos).unwrap_or(1);
    let mut generated = Vec::with_capacity(generate);
    for _ in 0..generate {
        let (next, _) = logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("a vocabulary");
        let next = next as u32;
        generated.push(next);
        if let Some(tokenizer) = &tokenizer {
            let piece = tokenizer.decode(&[next], false).unwrap_or_default();
            print!("{}", String::from_utf8_lossy(&piece));
            std::io::stdout().flush().ok();
        }
        if next == eos {
            break;
        }
        let window = reference.forward(&mut state, &[next], LogitRows::Last).expect("decode step");
        logits = window.logits_of(window.rows() - 1).expect("logits").to_vec();
    }
    println!();
    println!("generated: {}", generated.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    if let Some(tokenizer) = &tokenizer {
        let decoded = tokenizer.decode(&generated, true).unwrap_or_default();
        eprintln!("decoded: {}", String::from_utf8_lossy(&decoded));
    }
}
