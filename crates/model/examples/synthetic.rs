//! Writes the made-up models of `ares_model::synthetic` to files, so that
//! llama.cpp, the server or a test can run against the same weights.
//!
//! ```sh
//! cargo run --release -p ares-model --example synthetic -- OUT_DIR [f32|q8_0] [SEED] [TOKENS]
//! cargo run --release -p ares-model --example synthetic -- OUT_DIR qwen35-bytes [SEED]
//! cargo run --release -p ares-model --example synthetic -- OUT_DIR qwen35-served [SEED]
//! cargo run --release -p ares-model --example synthetic -- OUT_DIR qwen35-mtp [SEED] [tied]
//! cargo run --release -p ares-model --example synthetic -- OUT_DIR qwen3vl [SEED]
//! ```
//!
//! The first form is the model of the capture (`docs` of `tools/capture`):
//! eight blocks of width 64, weights in `f32` or `q8_0`, and a prompt of 48
//! tokens (`synthetic.gguf`, `prompt.tokens`). The `qwen35-*` forms write the
//! synthetic `qwen35` model (`Shape::byte_vocab`, `Shape::served` with its
//! matrices in `q4_K`, or the next-token block alone `Shape::nextn` and
//! `Synthetic::draft_bytes`) as `qwen35-*.gguf`; `qwen3vl` writes the made-up
//! image projector `qwen3vl.gguf`. `tools/q4synth` writes the `qwen4exp`
//! models.

use std::path::PathBuf;

use ares_core::GgmlType;
use ares_model::qwen3vl::synthetic::{Shape as ProjectorShape, Synthetic as Projector};
use ares_model::qwen35::synthetic::{Shape, Synthetic};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(out) = args.first().map(PathBuf::from) else {
        return Err(
            "usage: synthetic OUT_DIR [f32|q8_0|qwen35-bytes|qwen35-served|qwen35-mtp|qwen3vl]"
                .into(),
        );
    };
    let kind = args.get(1).map_or("f32", String::as_str);
    std::fs::create_dir_all(&out)?;
    let seed = |at: usize| -> Result<u64, Box<dyn std::error::Error>> {
        args.get(at).map_or(Ok(1), |s| s.parse::<u64>().map_err(|e| e.into()))
    };
    match kind {
        "f32" | "q8_0" => {
            let matrix_type = if kind == "f32" { GgmlType::F32 } else { GgmlType::Q8_0 };
            let seed = seed(2)?;
            let n: usize = args.get(3).map_or(Ok(48), |s| s.parse())?;
            let shape = Shape { matrix_type, seed, ..Shape::default() };
            let model = Synthetic::new(shape);
            let path = out.join(format!("synthetic-{kind}.gguf"));
            model.write(&path)?;
            // Capture README names `synthetic.gguf`; keep that name for the
            // f32 model the llama.cpp capture runs.
            if kind == "f32" {
                std::fs::rename(&path, out.join("synthetic.gguf"))?;
            }
            let tokens = prompt_tokens(&model.shape, n, seed);
            let text: Vec<String> = tokens.iter().map(u32::to_string).collect();
            std::fs::write(out.join("prompt.tokens"), text.join(" ") + "\n")?;
            println!(
                "{} and {n} tokens (seed {seed})",
                out.join(if kind == "f32" { "synthetic.gguf" } else { "synthetic-q8_0.gguf" })
                    .display()
            );
        }
        "qwen35-bytes" | "qwen35-served" => {
            let seed = seed(2)?;
            let shape = if kind == "qwen35-bytes" {
                Shape { seed, ..Shape::byte_vocab() }
            } else {
                Shape { seed, ..Shape::served() }
            };
            let path = out.join(format!("{kind}.gguf"));
            Synthetic::new(shape).write(&path)?;
            println!("{}", path.display());
        }
        "qwen35-mtp" => {
            let seed = seed(2)?;
            let tied = args.get(3).is_some_and(|a| a == "tied");
            let shape = Shape { seed, tied, ..Shape::byte_vocab() };
            let model = Synthetic::new(shape);
            let model_path = out.join("qwen35-mtp-model.gguf");
            let block_path = out.join("qwen35-mtp.gguf");
            model.write(&model_path)?;
            std::fs::write(&block_path, model.draft_bytes())?;
            println!("{} and {}", model_path.display(), block_path.display());
        }
        "qwen3vl" => {
            let seed = seed(2)?;
            let path = out.join("qwen3vl.gguf");
            Projector::new(ProjectorShape { seed, ..ProjectorShape::small() }).write(&path)?;
            println!("{}", path.display());
        }
        other => {
            return Err(format!(
                "unknown kind '{other}': f32, q8_0, qwen35-bytes, qwen35-served, qwen35-mtp or qwen3vl"
            )
            .into());
        }
    }
    Ok(())
}

/// The capture's prompt: `n` token ids over the vocabulary, the same formula
/// `tests/qwen35.rs` and `tools/capture/README.md` use.
fn prompt_tokens(shape: &Shape, n: usize, _seed: u64) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % shape.n_vocab) as u32).collect()
}
