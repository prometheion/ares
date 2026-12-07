//! The dense Qwen4 (Qwen4-27B, `docs/dev/studies/qwen4-dense.md`) on made-up files of GGUF
//! architecture `qwen4exp` with a dense feed-forward part in place of the experts
//! (`ares_model::qwen4exp::synthetic`, `Shape::small_dense`, `Shape::dense_35b`,
//! `Shape::dense_h`): what the files hold, and that llama.cpp's build of #33626 reads them.
//!
//! The comparison with llama.cpp runs only when `ARES_TEST_Q4CAPTURE` names a `q4capture`
//! built against such a build (`crates/model/tools/q4capture/README.md`); it runs on the CPU.

use std::path::{Path, PathBuf};

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_model::files::FileError;
use ares_model::qwen4exp::synthetic::{Layout, Shape, Synthetic, Types};
use ares_model::qwen4exp::{Config, Error};

/// Writes `bytes` as a model file of its own and opens it.
fn open(name: &str, bytes: &[u8]) -> Gguf {
    let path = dir().join(format!("q4d-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
}

/// The dense model with seed `seed`, with or without its n-gram layer.
fn dense(seed: u64, ngram: bool) -> Synthetic {
    let mut shape = Shape::small_dense();
    if !ngram {
        shape.ngram = None;
    }
    Synthetic { shape, ..Synthetic::small(seed) }
}

const EXPERT_KEYS: [&str; 4] = [
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
    "qwen4exp.expert_feed_forward_length",
    "qwen4exp.expert_shared_feed_forward_length",
];

#[test]
fn a_dense_file_carries_the_dense_keys_and_tensors_and_nothing_of_experts() {
    for ngram in [true, false] {
        let model = dense(3, ngram);
        let s = &model.shape;
        let ff = s.dense_ff.expect("a dense shape");
        for (name, bytes, block) in [
            ("plain", model.bytes(), false),
            ("merged", model.bytes_merged(None, false), false),
            ("block", model.bytes_merged(None, true), true),
        ] {
            let what = format!("{name}, n-gram {ngram}");
            let gguf = open(&format!("{name}-{ngram}"), &bytes);
            assert_eq!(gguf.u64("qwen4exp.feed_forward_length"), Some(ff as u64), "{what}");
            for key in EXPERT_KEYS {
                assert!(gguf.get(key).is_none(), "{what}: {key}");
            }
            assert_eq!(gguf.get("qwen4exp.ple.layers").is_some(), ngram, "{what}");
            let layers = s.n_layer + usize::from(block);
            for layer in 0..layers {
                for (part, dims) in
                    [("gate", [s.n_embd, ff]), ("up", [s.n_embd, ff]), ("down", [ff, s.n_embd])]
                {
                    let name = format!("blk.{layer}.ffn_{part}.weight");
                    let info = gguf.tensor(&name).unwrap_or_else(|| panic!("{what}: {name}"));
                    assert_eq!(info.dims.as_slice(), [dims[0] as u64, dims[1] as u64], "{name}");
                }
            }
            let expert_like = |name: &str| {
                name.contains("_exps") || name.contains("_shexp") || name.contains("ffn_gate_inp")
            };
            let found: Vec<&str> =
                gguf.tensors().iter().map(|t| t.name.as_str()).filter(|n| expert_like(n)).collect();
            assert!(found.is_empty(), "{what}: {found:?}");
            assert_eq!(
                gguf.tensor(&format!("blk.{}.nextn.eh_proj.weight", s.n_layer)).is_some(),
                block,
                "{what}"
            );
        }
    }
    // The MTP block alone, under the fork's names and as Strata packs one.
    let model = dense(3, false);
    let named = open("named-block", &model.draft_bytes_named(None, false));
    let layer = model.shape.n_layer;
    assert!(named.tensor(&format!("blk.{layer}.ffn_down.weight")).is_some());
    assert!(named.tensors().iter().all(|t| !t.name.contains("exps")));
    let packed = open("packed-block", &model.draft_bytes(None));
    assert!(packed.tensor("mtp.layers.0.mlp.gate_proj.weight").is_some());
    assert!(packed.tensors().iter().all(|t| !t.name.contains("expert")));
    // The widths per block, as a file may give them.
    let per_layer = open("per-layer", &model.bytes_with_widths_per_layer());
    let widths = per_layer.get("qwen4exp.feed_forward_length").expect("the key");
    assert_eq!(widths.as_u64(), None, "an array, not one value");
}

/// Before the configuration knows a dense feed-forward part, a dense file is refused by the
/// key it does not know.
#[test]
fn todays_configuration_refuses_a_dense_file_by_the_key_it_does_not_know() {
    let gguf = open("refused", &dense(1, true).bytes());
    let err = Config::from_gguf(&gguf).unwrap_err();
    assert!(
        matches!(err, Error::File(FileError::UnknownKey { ref key, .. }) if key == "qwen4exp.feed_forward_length"),
        "{err}"
    );
}

/// A file written a piece at a time is the file built in memory, byte for byte, in every
/// layout and type (made-up blocks included).
#[test]
fn a_streamed_file_is_the_file_built_in_memory() {
    let mut mixture = Synthetic::small(5).types(Types::Shipped);
    (mixture.shape.n_embd, mixture.shape.expert_ff, mixture.shape.shared_ff) = (64, 32, 32);
    let plain = dense(6, true);
    // Widths that IQ4_NL's blocks of 32 and Q4_K's of 256 divide.
    let mut quantized = dense(6, false).types(Types::Quantized);
    let q = &mut quantized.shape;
    (q.n_embd, q.dense_ff, q.state_size, q.head_dim) = (64, Some(64), 32, 32);
    let mut weights = dense(7, false).types(Types::Weights(GgmlType::Q4_K));
    let w = &mut weights.shape;
    (w.n_embd, w.dense_ff, w.n_v_heads, w.state_size, w.head_dim) = (256, Some(256), 4, 64, 64);
    let cases = [
        ("mixture", &mixture, Layout::Separate),
        ("mixture-merged", &mixture, Layout::Merged { block: true }),
        ("dense", &plain, Layout::Separate),
        ("dense-quantized", &quantized, Layout::Merged { block: false }),
        ("dense-q4k", &weights, Layout::Merged { block: true }),
    ];
    for (name, model, layout) in cases {
        let expected = match layout {
            Layout::Separate => model.bytes(),
            Layout::Merged { block } => model.bytes_merged(None, block),
        };
        let path = dir().join(format!("q4d-streamed-{name}.gguf"));
        model.write_streamed(&path, layout).expect("written");
        let streamed = std::fs::read(&path).expect("read back");
        assert!(
            streamed == expected,
            "{name}: {} against {} bytes",
            streamed.len(),
            expected.len()
        );
        let gguf = Gguf::open(&path).expect("a valid file");
        assert_eq!(model.plan(layout).len(), gguf.tensors().len(), "{name}");
    }
}

/// The parameters of T2 (the 35B's widths, dense) and of shape H (the guess of Qwen4-27B's)
/// as the design of Qwen4 dense counts them (`docs/dev/studies/qwen4-dense.md`): about 4.2 B
/// for T2, 28.9 B for H of which 27.7 B are not the embedding table, which stays in host
/// memory.
#[test]
fn the_large_dense_shapes_have_the_parameters_the_design_counts() {
    let count = |shape: Shape| {
        let model =
            Synthetic { shape, ..Synthetic::small(1) }.types(Types::Weights(GgmlType::Q4_K));
        let plan = model.plan(Layout::Merged { block: false });
        let values = |(_, dims, _): &(String, Vec<usize>, GgmlType)| dims.iter().product::<usize>();
        let all: usize = plan.iter().map(values).sum();
        let embedding: usize = plan.iter().filter(|t| t.0 == "token_embd.weight").map(values).sum();
        assert!(plan.iter().all(|t| !t.0.contains("exps") && !t.0.contains("shexp")));
        (all as f64 / 1e9, (all - embedding) as f64 / 1e9)
    };
    let (t2, _) = count(Shape::dense_35b());
    assert!((4.1..4.3).contains(&t2), "T2: {t2:.2} B");
    let (h, on_device) = count(Shape::dense_h());
    assert!((28.8..29.0).contains(&h), "H: {h:.2} B");
    assert!((27.6..27.8).contains(&on_device), "H on the device: {on_device:.2} B");
}

/// What llama.cpp's build with #33626 computes for a file: the logits of every row of `tokens`
/// (`[rows][n_vocab]`), from `q4capture` on the CPU with f32 caches, or `None` when
/// `ARES_TEST_Q4CAPTURE` is not set.
pub fn llama_logits(file: &Path, tokens: &[u32], name: &str) -> Option<Vec<f32>> {
    let Some(capture) = std::env::var_os("ARES_TEST_Q4CAPTURE") else {
        eprintln!("skipped: set ARES_TEST_Q4CAPTURE to a q4capture built against llama.cpp");
        return None;
    };
    let out = dir().join(format!("q4d-capture-{name}"));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("the test directory is writable");
    let list = out.join("prompt.tokens");
    let text: Vec<String> = tokens.iter().map(u32::to_string).collect();
    std::fs::write(&list, text.join(" ") + "\n").expect("written");
    let status = std::process::Command::new(capture)
        .args(["-m"])
        .arg(file)
        .args(["-ngl", "0", "-dev", "none", "-t", "4", "-c", "1024", "-b", "512", "-ub", "512"])
        .args(["-fa", "off", "-ctk", "f32", "-ctv", "f32"])
        .env("CAP_TOKENS", &list)
        .env("CAP_OUT", &out)
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdout(std::fs::File::create(out.join("log.txt")).expect("a log"))
        .stderr(std::fs::File::create(out.join("err.txt")).expect("a log"))
        .status()
        .expect("q4capture runs");
    assert!(status.success(), "q4capture failed, see {}", out.display());
    let bytes = std::fs::read(out.join("logits.f32")).expect("the logits");
    Some(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// llama.cpp's build of #33626 loads the dense files (with and without the n-gram layer, with
/// the MTP block after the layers) and gives finite logits for every row.
#[test]
fn llama_cpp_loads_the_dense_files_and_gives_finite_logits() {
    for (ngram, block) in [(true, false), (false, false), (false, true)] {
        let model = dense(1, ngram);
        let name = format!("finite-{ngram}-{block}");
        let path = dir().join(format!("q4d-{name}.gguf"));
        std::fs::write(&path, model.bytes_merged(None, block)).expect("written");
        let tokens = model.shape.tokens(24, 1);
        let Some(logits) = llama_logits(&path, &tokens, &name) else { return };
        assert_eq!(logits.len(), tokens.len() * model.shape.n_vocab, "{name}");
        assert!(logits.iter().all(|v| v.is_finite()), "{name}");
        let spread = logits.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(spread > 0.1, "{name}: logits of at most {spread}");
    }
}
