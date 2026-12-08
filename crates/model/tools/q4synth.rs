//! Writes the made-up `qwen4exp` model of `ares_model::qwen4exp::synthetic`
//! and a token sequence for it, for the comparison with the llama.cpp fork
//! (`tools/q4capture/README.md`).
//!
//! ```sh
//! cargo run --release -p ares-model --example q4synth -- OUT_DIR [f32|shipped|quantized] [SEED] [TOKENS]
//! cargo run --release -p ares-model --example q4synth -- OUT_DIR dense-[f32|shipped|quantized] [SEED] [TOKENS]
//! cargo run --release -p ares-model --example q4synth -- OUT_DIR [dense-35b|dense-h] TYPE [SEED] [bytes]
//! ```
//!
//! writes `OUT_DIR/synthetic-<types>.gguf` and `OUT_DIR/prompt.tokens` (ids
//! separated by blanks). The defaults are `f32`, seed 1 and 48 tokens. `dense-*`
//! writes the dense model (`Shape::small_dense`, the dense Qwen4 of
//! `docs/dev/studies/qwen4-dense.md`) with its MTP block after the layers, as
//! llama.cpp's converter lays a file out. `dense-35b` and `dense-h` write the large
//! dense shapes (`Shape::dense_35b`, `Shape::dense_h`) a piece at a time, every
//! matrix in the weight type `TYPE` (a ggml type name, as `q4_k`), with the MTP
//! block, as `OUT_DIR/<shape>-<type>.gguf`; with `bytes`, with a byte-level vocabulary
//! (`Shape::byte_vocab`), which the server's tokenizer reads, as
//! `OUT_DIR/<shape>-<type>-bytes.gguf`, so that `ares` serves it.

use std::path::PathBuf;

use ares_core::ggml_type::ALL_TYPES;
use ares_model::qwen4exp::synthetic::{Layout, Shape, Synthetic, Types};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(out) = args.first().map(PathBuf::from) else {
        return Err("usage: q4synth OUT_DIR [f32|shipped|quantized] [SEED] [TOKENS]".into());
    };
    let kind = args.get(1).map_or("f32", String::as_str);
    std::fs::create_dir_all(&out)?;
    let large = match kind {
        "dense-35b" => Some(Shape::dense_35b()),
        "dense-h" => Some(Shape::dense_h()),
        _ => None,
    };
    if let Some(shape) = large {
        let name = args.get(2).ok_or("the large shapes need a weight type")?;
        let ty = ALL_TYPES
            .into_iter()
            .find(|ty| ty.is_weight() && ty.name().eq_ignore_ascii_case(name))
            .ok_or_else(|| format!("no weight type '{name}'"))?;
        let seed: u64 = args.get(3).map_or(Ok(1), |s| s.parse())?;
        let byte_vocab = match args.get(4).map(String::as_str) {
            None => false,
            Some("bytes") => true,
            Some(other) => return Err(format!("unknown switch '{other}' (bytes)").into()),
        };
        let shape = Shape { byte_vocab, ..shape };
        let model = Synthetic { shape, ..Synthetic::small(seed) }.types(Types::Weights(ty));
        let suffix = if byte_vocab { "-bytes" } else { "" };
        let path = out.join(format!("{kind}-{name}{suffix}.gguf"));
        model.write_streamed(&path, Layout::Merged { block: true })?;
        println!("{}", path.display());
        return Ok(());
    }
    let (dense, types) = match kind.strip_prefix("dense-") {
        Some(types) => (true, types),
        None => (false, kind),
    };
    let types = match types {
        "f32" => Types::F32,
        "shipped" => Types::Shipped,
        "quantized" => Types::Quantized,
        other => return Err(format!("unknown tensor types '{other}'").into()),
    };
    let seed: u64 = args.get(2).map_or(Ok(1), |s| s.parse())?;
    let n: usize = args.get(3).map_or(Ok(48), |s| s.parse())?;

    let path = out.join(format!("synthetic-{kind}.gguf"));
    let model = match dense {
        true => Synthetic { shape: Shape::small_dense(), ..Synthetic::small(seed) },
        false => Synthetic::small(seed),
    }
    .types(types);
    match dense {
        true => std::fs::write(&path, model.bytes_merged(None, true))?,
        false => model.write(&path)?,
    }
    let tokens = model.shape.tokens(n, seed);
    let text: Vec<String> = tokens.iter().map(u32::to_string).collect();
    std::fs::write(out.join("prompt.tokens"), text.join(" ") + "\n")?;
    println!("{} and {n} tokens (seed {seed})", path.display());
    Ok(())
}
