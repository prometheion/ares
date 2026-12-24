//! The dense Qwen4 (Qwen4-27B, `docs/dev/studies/qwen4-dense.md`) on made-up files of GGUF
//! architecture `qwen4exp` with a dense feed-forward part in place of the experts
//! (`ares_model::qwen4exp::synthetic`, `Shape::small_dense`, `Shape::dense_35b`,
//! `Shape::dense_h`): what the files hold, and that llama.cpp's build of #33626 reads them.
//!
//! The comparison with llama.cpp runs only when `ARES_TEST_Q4CAPTURE` names a `q4capture`
//! built against such a build (`crates/model/tools/q4capture/README.md`); it runs on the CPU.
//! T2 on the dense pipeline against the reference runs on CUDA when `ARES_TEST_QWEN4_T2` names
//! its file (`q4synth OUT dense-35b q4_k`); its reference takes minutes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::qwen4exp::device::{Session, SessionOptions};
use ares_model::qwen4exp::synthetic::{Layout, Shape, Synthetic, Types};
use ares_model::qwen4exp::weights::FeedForwardWeights;
use ares_model::qwen4exp::{
    Config, Error, FeedForward, LogitRows, MtpState, MtpWeights, Reference, SelectionRule,
    SequenceState, Weights,
};

mod common;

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

/// The dense feed-forward part's width.
const FF: &str = "qwen4exp.feed_forward_length";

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
            assert_eq!(gguf.u64(FF), Some(ff as u64), "{what}");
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
    let widths = per_layer.get(FF).expect("the key");
    assert_eq!(widths.as_u64(), None, "an array, not one value");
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

/// A dense file loads: a dense feed-forward part of the file's width in every layer and in the
/// MTP block (after the layers, alone under the fork's names, and as Strata packs one), the
/// widths given once or per block; the mixture pipeline refuses the configuration by name.
#[test]
fn a_dense_file_loads_with_a_dense_feed_forward_part_in_every_layer_and_its_block() {
    let model = dense(2, true);
    let ff = model.shape.dense_ff.unwrap();
    // Widths per block in a file without the block's say nothing of the block: its tensors
    // give its width then.
    let dense_of = |config: &Config, block: Option<FeedForward>| {
        assert!(config.is_dense() && config.mixture.is_none());
        assert_eq!(config.feed_forward, vec![FeedForward::Dense { ff }; config.n_layer]);
        assert_eq!(config.block_feed_forward, block);
    };
    let check_ffn = |ffn: &FeedForwardWeights<'_>, what: &str| match ffn {
        FeedForwardWeights::Dense(d) => {
            assert_eq!((d.gate.rows(), d.gate.cols()), (ff, model.shape.n_embd), "{what}");
            assert_eq!((d.up.rows(), d.up.cols()), (ff, model.shape.n_embd), "{what}");
            assert_eq!((d.down.rows(), d.down.cols()), (model.shape.n_embd, ff), "{what}");
        }
        FeedForwardWeights::Experts(_) => panic!("{what}: experts in a dense model"),
    };
    for (name, bytes) in [
        ("loads", model.bytes()),
        ("loads-per-layer", model.bytes_with_widths_per_layer()),
        ("loads-block", model.bytes_merged(None, true)),
    ] {
        let gguf = open(name, &bytes);
        let config = Config::from_gguf(&gguf).expect("config");
        let block = (name != "loads-per-layer").then_some(FeedForward::Dense { ff });
        dense_of(&config, block);
        let weights = Weights::load(&gguf, &config).expect("weights");
        for (layer, w) in weights.layers.iter().enumerate() {
            check_ffn(&w.ffn, &format!("{name}, layer {layer}"));
        }
        let err = config.clone().mixture_only().unwrap_err();
        assert!(matches!(err, Error::Dense), "{err}");
        assert!(err.to_string().contains("dense"), "{err}");
        if name == "loads-block" {
            let head = MtpWeights::load(&gguf, &config).expect("the block after the layers");
            check_ffn(&head.layer.ffn, "the block after the layers");
            assert!(head.expert_places(&gguf).is_none());
            for (form, file) in [
                ("named", open("loads-named", &model.draft_bytes_named(None, false))),
                ("packed", open("loads-packed", &model.draft_bytes(None))),
            ] {
                let head = MtpWeights::load(&file, &config).expect(form);
                check_ffn(&head.layer.ffn, form);
            }
        }
    }
}

/// The shape the dense pipeline reads of a dense Qwen4 says what its configuration says: the
/// streams and their mixer's rank, an indexer on every attention layer, the recurrent output
/// gated by the sigmoid, the dense width of every layer; and the bytes the estimate counts for
/// what Qwen4 adds (a row of the streams, the indexer's pooled keys of a page and its carry).
#[test]
fn the_dense_shape_of_a_dense_qwen4_is_its_configuration() {
    use ares_model::dense::LayerKind;
    let model = dense(3, false);
    let gguf = open("shape", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let shape = config.shape();
    assert_eq!(shape.n_layer(), config.n_layer);
    let s = &model.shape;
    assert_eq!(
        (shape.n_embd, shape.n_stream, shape.mixer_rank),
        (s.n_embd, s.n_stream, s.mixer_rank)
    );
    assert_eq!(shape.ff, vec![model.shape.dense_ff.unwrap(); config.n_layer]);
    assert_eq!(shape.recurrent.gate, ares_gpu::OutputGate::Sigmoid);
    assert_eq!(shape.recurrent.head_k_dim, config.recurrent.head_dim);
    assert_eq!(shape.recurrent.value_dim(), config.recurrent.value_dim());
    for (layer, kind) in shape.layers.iter().enumerate() {
        match kind {
            LayerKind::Attention { indexer: Some(ix) } => {
                assert!(config.is_attention(layer));
                assert_eq!(
                    (ix.n_head, ix.key_dim),
                    (config.indexer.n_head, config.indexer.key_dim)
                );
                assert_eq!(ix.dense_limit(), config.indexer.dense_limit());
            }
            LayerKind::Recurrent => assert!(!config.is_attention(layer)),
            other => panic!("layer {layer}: {other:?}"),
        }
    }
    assert_eq!(shape.attention.n_head_kv, config.attention.n_head_kv);
    assert_eq!(shape.attention.rope.sections, config.attention.rope.sections);
}

/// The tensors by role the dense pipeline reads of a dense Qwen4 are the file's: the stream
/// mixers of every layer and of the head, the indexer of every attention layer, the dense
/// feed-forward parts; a file with the n-gram block or with experts is refused by name.
#[test]
fn the_dense_tensors_of_a_dense_qwen4_are_the_files_tensors() {
    use ares_model::dense::MixerTensors;
    use ares_model::qwen4exp::weights::Mixer;
    let model = dense(4, false);
    let gguf = open("tensors", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let same = |a: &ares_model::files::Matrix<'_>, b: &ares_model::files::Matrix<'_>| {
        a.bytes().as_ptr() == b.bytes().as_ptr() && a.bytes().len() == b.bytes().len()
    };
    let tensors = weights.clone().dense_tensors().expect("a dense model");
    assert!(tensors.output_norm.is_empty() && tensors.mtp.is_none());
    assert!(same(tensors.output.as_ref().unwrap(), &weights.output));
    let head = tensors.head_mixer.as_ref().expect("the head's mixer");
    assert!(same(&head.down, &weights.output_mixer.down) && head.inject.is_none());
    for (layer, (t, w)) in tensors.layers.iter().zip(&weights.layers).enumerate() {
        let streams = t.streams.as_ref().expect("the stream mixers");
        assert!(same(&streams.mixer.up, &w.attn_mixer.up), "layer {layer}");
        assert!(same(&streams.ffn.down, &w.ffn_mixer.down), "layer {layer}");
        assert_eq!(streams.mixer.norm, w.attn_mixer.norm, "layer {layer}");
        match (&t.mixer, &w.mixer) {
            (MixerTensors::Attention(a), Mixer::Attention(b)) => {
                let ix = a.indexer.as_ref().expect("the indexer");
                assert!(same(&ix.q, &b.indexer_q) && same(&ix.k, &b.indexer_k), "layer {layer}");
                assert_eq!(ix.k_norm, b.indexer_k_norm, "layer {layer}");
                assert!(same(&a.q, &b.q) && same(&a.out, &b.out), "layer {layer}");
            }
            (MixerTensors::Recurrent(a), Mixer::Recurrent(b)) => {
                assert!(same(&a.qkv, &b.qkv) && same(&a.out, &b.out), "layer {layer}");
                assert_eq!(a.a, b.a, "layer {layer}");
            }
            _ => panic!("layer {layer}: another kind"),
        }
    }
    let with_ngram = dense(4, true);
    let gguf = open("tensors-ngram", &with_ngram.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let err = Weights::load(&gguf, &config).unwrap().dense_tensors().unwrap_err();
    assert!(err.to_string().contains("n-gram"), "{err}");
    let mixture = Synthetic::small(4);
    let gguf = open("tensors-experts", &mixture.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let err = Weights::load(&gguf, &config).unwrap().dense_tensors().unwrap_err();
    assert!(err.to_string().contains("experts") || err.to_string().contains("n-gram"), "{err}");
}

/// `gguf`'s file again, without the keys in `drop` and with what `add` adds: a file the made-up
/// writer does not write.
fn rewritten(gguf: &Gguf, drop: &[&str], add: impl FnOnce(GgufBuilder) -> GgufBuilder) -> Vec<u8> {
    let mut file = GgufBuilder::new();
    for (key, ty, bytes) in gguf.raw_metadata() {
        if !drop.contains(&key) {
            file = file.raw(key, ty, bytes);
        }
    }
    file = add(file);
    for t in gguf.tensors() {
        file = file.tensor(&t.name, t.dims.as_slice(), t.ty, gguf.data(t).to_vec());
    }
    file.build()
}

/// The layers have experts or a dense feed-forward part, never both and never neither: a file
/// with keys of both kinds, or with neither, is refused naming them, whatever the rest of the
/// file is.
#[test]
fn a_file_with_both_kinds_of_feed_forward_keys_or_with_neither_is_refused_by_name() {
    let dense_file = open("kind-dense", &dense(5, false).bytes());
    let mixture_file = open("kind-mixture", &Synthetic::small(5).bytes());
    for (name, file) in [("kind-dense-again", &dense_file), ("kind-mixture-again", &mixture_file)] {
        let again = open(name, &rewritten(file, &[], |b| b));
        let config = Config::from_gguf(&again).expect("the file rewritten as it was");
        assert_eq!(config, Config::from_gguf(file).expect("the file"), "{name}");
    }
    let refused = |name: &str, bytes: Vec<u8>, keys: &[&str]| {
        let err = Config::from_gguf(&open(name, &bytes)).expect_err(name);
        assert!(matches!(err, Error::Inconsistent { .. }), "{name}: {err}");
        for key in keys {
            assert!(err.to_string().contains(key), "{name}: {err} does not name {key}");
        }
    };
    // Both: a mixture with a dense width, a dense model with any one of the expert keys.
    let both = rewritten(&mixture_file, &[], |b| b.u32(FF, 64));
    refused("kind-both-mixture", both, &[EXPERT_KEYS[0], FF]);
    for key in EXPERT_KEYS {
        let both = rewritten(&dense_file, &[], |b| b.u32(key, 4));
        refused(&format!("kind-both-{key}"), both, &[key, FF]);
    }
    // Neither.
    let neither = rewritten(&dense_file, &[FF], |b| b);
    refused("kind-neither-dense", neither, &[EXPERT_KEYS[0], FF]);
    let neither = rewritten(&mixture_file, &EXPERT_KEYS, |b| b);
    refused("kind-neither-mixture", neither, &[EXPERT_KEYS[0], FF]);
}

/// The mixture's device session refuses a dense model by name before it looks for a device.
#[test]
fn the_mixtures_session_refuses_a_dense_model_by_name() {
    let gguf = open("session", &dense(6, false).bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let opened = Session::open(
        &gguf,
        &config,
        &weights,
        Vec::<ares_cuda::Device>::new(),
        SessionOptions::default(),
    );
    let err = opened.expect_err("a dense model on the mixture's session");
    assert_eq!(err.to_string(), Error::Dense.to_string());
}

/// A dense layer routes nothing and its rows have the same bits alone, in a window and after
/// a commit, as a mixture's do; the MTP block drafts.
#[test]
fn the_reference_runs_a_dense_model_and_its_block() {
    let model = dense(4, true).types(Types::Shipped);
    let gguf = open("reference", &model.bytes_merged(None, true));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let head = MtpWeights::load(&gguf, &config).expect("the block");
    let reference = Reference::new(&config, &weights).keep_residual(true);
    let toks = model.shape.tokens(23, 3);
    let state = SequenceState::new(&config);
    let window = reference.window(&state, &toks, LogitRows::All).expect("window");
    assert!(window.logits.iter().all(|v| v.is_finite()));
    assert!(window.routing.iter().all(|r| r.ids.is_empty()), "a dense layer routes nothing");
    let mut committed = SequenceState::new(&config);
    for (t, &token) in toks.iter().enumerate() {
        let row = reference.window(&committed, &[token], LogitRows::All).expect("a row");
        assert_eq!(bits(row.logits_of(0).unwrap()), bits(window.logits_of(t).unwrap()), "{t}");
        reference.commit(&mut committed, &row, 1).expect("commit");
    }
    let rt = &window.trunk_out;
    let drafts = reference
        .draft_window(
            &head,
            &MtpState::new(),
            &rt[..22 * config.wide()],
            &toks[1..],
            LogitRows::All,
        )
        .expect("the block's window");
    assert_eq!(drafts.rows(), 22);
    assert!(drafts.logits.iter().all(|v| v.is_finite()));
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The reference against llama.cpp's build of #33626 on the dense model (`f32`, seed 1, 48
/// tokens, the n-gram layer, CPU, `f32` caches): the logits of the rows llama.cpp computed,
/// within the tolerance of the mixture's cross-check (`tests/qwen4exp.rs`, 2e-4); and, with
/// `ARES_TEST_Q4CAPTURE`, every row of the dense models with and without the n-gram layer and
/// the MTP block after the layers, run anew.
#[test]
fn the_dense_reference_gives_what_llama_cpp_computed() {
    let model = dense(1, true);
    let gguf = open("llama", &model.bytes_merged(None, true));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).selection_rule(RULE);
    let toks = model.shape.tokens(48, 1);
    let window = reference.window(&SequenceState::new(&config), &toks, LogitRows::All).unwrap();
    let close = |got: &[f32], want: &[f32], what: &str| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 2e-4, "{what}: {g} against llama.cpp's {w}");
        }
    };
    for (row, want) in CAPTURED {
        close(&window.logits_of(row).unwrap()[..6], &want, &format!("row {row}"));
    }

    for (ngram, block) in [(true, true), (false, false)] {
        let model = dense(1, ngram);
        let name = format!("live-{ngram}-{block}");
        let path = dir().join(format!("q4d-{name}.gguf"));
        let bytes = model.bytes_merged(None, block);
        std::fs::write(&path, &bytes).expect("written");
        let gguf = Gguf::open(&path).expect("a valid file");
        let config = Config::from_gguf(&gguf).expect("config");
        let weights = Weights::load(&gguf, &config).expect("weights");
        let reference = Reference::new(&config, &weights).selection_rule(RULE);
        let window = reference.window(&SequenceState::new(&config), &toks, LogitRows::All).unwrap();
        let Some(logits) = llama_logits(&path, &toks, &name) else { return };
        let v = config.n_vocab;
        let mut worst = 0f64;
        for row in 0..toks.len() {
            let (got, want) = (window.logits_of(row).unwrap(), &logits[row * v..(row + 1) * v]);
            let diff: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
            let norm: f64 = want.iter().map(|w| f64::from(*w).powi(2)).sum();
            worst = worst.max((diff / norm).sqrt());
            close(got, want, &format!("{name}, row {row}"));
        }
        eprintln!("{name}: the worst row's logits are {worst:.1e} of their RMS from llama.cpp's");
    }
}

/// The selection rule of llama.cpp's build of #33626: the best `top_k / block` whole blocks and
/// the tail (with Strata's cell budget the rows that select differ by up to 1.6 in a logit).
const RULE: SelectionRule = SelectionRule::WholeBlocks;

/// The first six logits llama.cpp's build of #33626 computed (CPU, `f32` caches, one decode
/// call of the 48 tokens) for rows 0, 20 and 47 of the dense model with its n-gram layer and
/// its MTP block after the layers, seed 1 (2026-12-07): upstream at the merge of #33626,
/// commit `74e7f44650e2` of https://github.com/ggml-org/llama.cpp.
const CAPTURED: [(usize, [f32; 6]); 3] = [
    (0, [3.81263, 0.206335, 0.701576, -0.888979, 2.037, 0.166168]),
    (20, [1.69999, -2.00909, 1.76153, -0.0255823, 1.07543, -0.923373]),
    (47, [-0.836691, 1.51336, -1.98177, 0.666673, -0.217316, -0.613887]),
];

/// How far a row of logits is from another, as a share of the other's RMS.
fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        diff += (f64::from(*g) - f64::from(*w)).powi(2);
        norm += f64::from(*w).powi(2);
    }
    (diff / norm.max(1e-30)).sqrt()
}

/// How far `token` falls behind the best of `logits`, as a share of their RMS.
fn behind(logits: &[f32], token: u32) -> f64 {
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let rms =
        (logits.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / logits.len() as f64).sqrt();
    f64::from(best - logits[token as usize]) / rms.max(1e-30)
}

fn arg_max(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// The dense pipeline runs a dense Qwen4 (`qwen4exp::Architecture`, Q7): a made-up dense file of
/// three streams (T1 at sizes the kernels take, with a budget of 128 cells, so that the rows stay
/// within the indexer's dense limit) gives the reference's logits on
/// one CUDA device, in steps of one to twelve rows and through a draft window and its commit.
/// Rows past the dense limit are
/// `the_dense_pipeline_selects_past_its_dense_limit_as_the_reference`'s.
#[test]
fn the_dense_pipeline_runs_a_dense_qwen4_as_the_reference_within_its_dense_limit() {
    // On Vulkan the stream mixers are read through the chain of separate kernels, which has
    // the exact products (a device without the fused read).
    if let Some(device) = common::gpu::gpu() {
        dense_pipeline_on(device);
    }
    if let Some(device) = common::gpu::vulkan() {
        dense_pipeline_on(device);
    }
}

fn dense_pipeline_on<D: ares_gpu::GpuDevice>(device: &D) {
    use ares_cuda::{CacheFormat, Segment};
    use ares_model::dense::{DenseArchitecture, Harness, Options};
    use ares_model::qwen4exp::Architecture;
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let model = dense_at_kernel_sizes(7);
    let gguf = open("dense-pipeline", &model.bytes());
    let config = Architecture::config(&gguf).expect("a dense qwen4exp file");
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let tensors = Architecture::tensors(&gguf, &config).unwrap();
    let dense = Architecture::shape(&config);
    let limit = config.indexer.dense_limit();
    for kv in [CacheFormat::F16, CacheFormat::Q8] {
        let opts = Options {
            kv: (kv, kv),
            max_rows: 24,
            logit_rows: 8,
            window_rows: 8,
            ..Options::default()
        };
        let mut harness =
            Harness::<D::Gpu, Architecture>::open(device, &dense, &tensors, &opts, 1, 256).unwrap();
        let tokens = model.shape.tokens(80, 9);
        let mut state = SequenceState::new(&config);
        let (mut at, mut worst, mut behind_most) = (0usize, 0.0f64, 0.0f64);
        for n in [8usize, 1, 5, 12, 1, 1, 3, 9, 1, 7, 17] {
            let step = &tokens[at..at + n];
            let segment =
                [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: at as i32, direct: true }];
            let got = harness.step(&segment, step, &[n as u32 - 1]).unwrap();
            // A step of a prompt launched block by block (past 16 rows) says how far it has
            // got as the host waits, block by block, up to all of it (#86); a shorter one
            // says nothing.
            let (share, marks) = harness.progress();
            match n > 16 {
                true => assert_eq!((share, marks), (1_000_001, config.n_layer), "{n} rows"),
                false => assert_eq!((share, marks), (0, 0), "{n} rows"),
            }
            let window = reference.window(&state, step, LogitRows::Last).unwrap();
            let want = window.logits_of(n - 1).unwrap();
            worst = worst.max(rel_rms(&got, want));
            behind_most = behind_most.max(behind(want, arg_max(&got)));
            reference.commit(&mut state, &window, n).unwrap();
            at += n;
        }
        // A window of the next token and three drafts that are not the text's; one accepted.
        let mut drafts = vec![tokens[at]];
        drafts.extend(tokens[at + 1..at + 4].iter().map(|t| (t + 7) % config.n_vocab as u32));
        let window_rows = [Segment { row0: 0, n_rows: 4, slot: 0, pos0: at as i32, direct: false }];
        let got = harness.step(&window_rows, &drafts, &[0, 1, 2, 3]).unwrap();
        let want_window = reference.window(&state, &drafts, LogitRows::All).unwrap();
        let n_vocab = config.n_vocab;
        for row in 0..4 {
            let want = want_window.logits_of(row).unwrap();
            worst = worst.max(rel_rms(&got[row * n_vocab..(row + 1) * n_vocab], want));
        }
        harness.commit(&[1]).unwrap();
        reference.commit(&mut state, &want_window, 1).unwrap();
        at += 1;
        // The next certain row reads the committed state.
        let next = [tokens[at]];
        let segment = [Segment { row0: 0, n_rows: 1, slot: 0, pos0: at as i32, direct: true }];
        let got = harness.step(&segment, &next, &[0]).unwrap();
        let window = reference.window(&state, &next, LogitRows::Last).unwrap();
        worst = worst.max(rel_rms(&got, window.logits_of(0).unwrap()));
        eprintln!(
            "RES {backend} dense Qwen4, K/V {kv:?}: {at} cells, logits within {worst:.2e} of the reference \
             (relative RMS); the picks at most {behind_most:.3} of the RMS behind its best"
        );
        assert!(worst < 5e-2, "{kv:?}: logits {worst:.2e} from the reference");
        assert!(behind_most < 0.13, "{kv:?}: a pick {behind_most:.3} behind the reference's best");
        assert!(at < limit, "the text stays within the dense limit of {limit} cells");
    }
}

/// Past the indexer's dense limit (Q7): T1 at the kernels' sizes (a budget of 128 cells, so
/// rows select from cell 131 on) on the dense pipeline against the reference, its rows reading
/// the cells the indexer selects: a prompt in steps of 16 rows to past twice the limit, rows
/// of one, draft windows past the limit with some drafts accepted, and the rows after them; in
/// K/V formats without and with a tile mean (exact entries, and the shadow rows of a window
/// across a tile's leaving point). Every logit within a few hundredths of the reference's
/// (relative RMS) and every pick its best or a near tie. Again in K/V `f16` with an indexer of
/// 16 heads of 256 (transformers' dense default, #254), whose queries, raw keys, pooled keys in
/// the pages and kept keys are the widest the dense part sizes.
#[test]
fn the_dense_pipeline_selects_past_its_dense_limit_as_the_reference() {
    if let Some(device) = common::gpu::gpu() {
        past_the_limit_on(device);
    }
    if let Some(device) = common::gpu::vulkan() {
        past_the_limit_on(device);
    }
}

/// A choice of blocks whose last block taken and first left score within this of each other
/// (relative) is a near tie: the device's scores, from inputs a few thousandths off the
/// reference's, may order them the other way round.
const SELECTION_TIE: f32 = 3e-2;

/// The narrowest margin of a row's choice of blocks over the attention layers: the relative
/// gap between the scores of the last block taken and the first left (the reference's
/// `Observer::selection`).
#[derive(Default)]
struct Gaps(Vec<f32>);

impl Gaps {
    fn gap(&self, row: usize) -> f32 {
        self.0.get(row).copied().unwrap_or(f32::MAX)
    }
}

impl ares_model::qwen4exp::Observer for Gaps {
    fn selection(&mut self, _layer: usize, row: usize, cells: &[u32], scores: &[f32]) {
        if self.0.len() <= row {
            self.0.resize(row + 1, f32::MAX);
        }
        let taken = |j: usize| cells.iter().any(|c| *c as usize / 4 == j);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        let picked = order.iter().take_while(|j| taken(**j)).count();
        if picked > 0 && picked < scores.len() {
            let (a, b) = (scores[order[picked - 1]], scores[order[picked]]);
            let gap = (a - b).abs() / a.abs().max(b.abs()).max(1e-6);
            self.0[row] = self.0[row].min(gap);
        }
    }
}

fn past_the_limit_on<D: ares_gpu::GpuDevice>(device: &D) {
    use ares_cuda::CacheFormat;
    let kvs = [CacheFormat::F16, CacheFormat::Q8, CacheFormat::Q4];
    past_the_limit_of(device, "3x128", dense_at_kernel_sizes(7), &kvs);
    let shape = Shape { indexer_heads: 16, indexer_dim: 256, ..Shape::small_dense_kernels() };
    let wide = Synthetic { shape, ..Synthetic::small(7) };
    past_the_limit_of(device, "16x256", wide, &[CacheFormat::F16]);
}

fn past_the_limit_of<D: ares_gpu::GpuDevice>(
    device: &D,
    indexer: &str,
    model: Synthetic,
    kvs: &[ares_cuda::CacheFormat],
) {
    use ares_cuda::Segment;
    use ares_model::dense::{DenseArchitecture, Harness, Options};
    use ares_model::qwen4exp::Architecture;
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let gguf = open(&format!("dense-past-limit-{indexer}"), &model.bytes());
    let config = Architecture::config(&gguf).expect("a dense qwen4exp file");
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let tensors = Architecture::tensors(&gguf, &config).unwrap();
    let dense = Architecture::shape(&config);
    let limit = config.indexer.dense_limit();
    let n_vocab = config.n_vocab;
    for &kv in kvs {
        let opts = Options {
            kv: (kv, kv),
            max_rows: 16,
            logit_rows: 16,
            window_rows: 8,
            ..Options::default()
        };
        let mut harness =
            Harness::<D::Gpu, Architecture>::open(device, &dense, &tensors, &opts, 1, 640).unwrap();
        let tokens = model.shape.tokens(560, 21);
        let mut state = SequenceState::new(&config);
        let (mut at, mut worst, mut behind_most, mut rows) = (0usize, 0.0f64, 0.0f64, 0usize);
        // Until a row's choice of blocks is a near tie, the device reads the reference's cells
        // and its logits are held as within the limit; after it, the cells it reads (and so
        // the keys and values later rows read) may part from the reference's at that tie.
        let (mut tight, mut tight_rows, mut tight_worst) = (true, 0usize, 0.0f64);
        let mut judge = |got: &[f32], want: &[f32], gap: f32| {
            let e = rel_rms(got, want);
            tight &= gap >= SELECTION_TIE;
            if tight {
                tight_rows += 1;
                tight_worst = tight_worst.max(e);
            }
            worst = worst.max(e);
            behind_most = behind_most.max(behind(want, arg_max(got)));
            rows += 1;
        };
        // (rows, drafts accepted): a direct step, or a window of the text's next token and
        // drafts that are not the text's.
        // Steps of 13 rows, so that blocks of 4 cells begin in one step and end in the next
        // (the carry); draft windows across cells 384 and 512, where a tile leaves the newest
        // cells a K/V format with a tile mean keeps exact (`q4`: 256), so that their rows from
        // there on read it converted (the shadow rows of the tables).
        let mut plan: Vec<(usize, Option<u32>)> = vec![(13, None); 22];
        plan.extend([(1, None), (1, None), (5, None), (4, Some(2)), (1, None), (6, Some(0))]);
        plan.extend([(1, None), (16, None), (15, None), (3, Some(3)), (1, None), (8, Some(1))]);
        plan.extend([(16, None), (16, None), (14, None), (2, None), (6, Some(4))]);
        plan.extend(vec![(16, None); 7]);
        plan.extend(vec![(1, None); 10]);
        plan.extend([(8, Some(5)), (1, None), (1, None)]);
        for (n, window) in plan {
            match window {
                None => {
                    let step = &tokens[at..at + n];
                    let segment = [Segment {
                        row0: 0,
                        n_rows: n as u32,
                        slot: 0,
                        pos0: at as i32,
                        direct: true,
                    }];
                    let wanted: Vec<u32> = (0..n as u32).collect();
                    let got = harness.step(&segment, step, &wanted).unwrap();
                    let mut gaps = Gaps::default();
                    let want =
                        reference.window_observed(&state, step, LogitRows::All, &mut gaps).unwrap();
                    for row in 0..n {
                        let got = &got[row * n_vocab..(row + 1) * n_vocab];
                        judge(got, want.logits_of(row).unwrap(), gaps.gap(row));
                    }
                    reference.commit(&mut state, &want, n).unwrap();
                    at += n;
                }
                Some(accepted) => {
                    let mut drafts = vec![tokens[at]];
                    drafts.extend(
                        tokens[at + 1..at + n].iter().map(|t| (t + 7) % config.n_vocab as u32),
                    );
                    let segment = [Segment {
                        row0: 0,
                        n_rows: n as u32,
                        slot: 0,
                        pos0: at as i32,
                        direct: false,
                    }];
                    let wanted: Vec<u32> = (0..n as u32).collect();
                    let got = harness.step(&segment, &drafts, &wanted).unwrap();
                    let mut gaps = Gaps::default();
                    let want = reference
                        .window_observed(&state, &drafts, LogitRows::All, &mut gaps)
                        .unwrap();
                    for row in 0..n {
                        let got = &got[row * n_vocab..(row + 1) * n_vocab];
                        judge(got, want.logits_of(row).unwrap(), gaps.gap(row));
                    }
                    let counted = accepted.max(1);
                    harness.commit(&[counted]).unwrap();
                    reference.commit(&mut state, &want, counted as usize).unwrap();
                    at += counted as usize;
                }
            }
        }
        eprintln!(
            "RES {backend} dense Qwen4 (indexer {indexer}) past the dense limit of {limit}, \
             K/V {kv:?}: {at} cells; \
             the {tight_rows} rows before the first near tie of a selection within \
             {tight_worst:.2e} of the reference (relative RMS), all {rows} within {worst:.2e}; \
             the picks at most {behind_most:.3} of the RMS behind its best"
        );
        assert_eq!(at, 515, "the text reaches past the dense limit");
        assert!(tight_rows > limit, "rows past the limit before the first near tie");
        assert!(tight_worst < 5e-2, "{kv:?}: logits {tight_worst:.2e} from the reference");
        // Past a near tie the rows read other cells than the reference's now and then, and
        // later rows other keys and values: their logits part by a few hundredths of their
        // RMS, and the picks stay the reference's best or a near tie.
        assert!(worst < 0.15, "{kv:?}: logits {worst:.2e} from the reference");
        assert!(behind_most < 0.13, "{kv:?}: a pick {behind_most:.3} behind the reference's best");
    }
}

/// The dense estimate counts every matrix a dense Qwen4 puts on its device: the stream mixers
/// of each half and of the head, and the indexer's two products, beside the layers' own (until
/// 2026-12-08 it left the mixers out, and with the cap at the dense limit gone T2's context
/// took the room of 0.67 GiB of them: the load failed to reserve its weights). The file's
/// matrices but the embedding table (in host memory), the MTP block (not built here yet) and
/// the convolutions' taps.
#[test]
fn the_dense_estimate_counts_the_stream_mixers_and_the_indexer() {
    use ares_model::dense::{Estimate, Options, Spread};
    use ares_model::qwen4exp::Architecture;
    let model = dense_at_kernel_sizes(5);
    let gguf = open("dense-estimate", &model.bytes_merged(None, true));
    let estimate = Estimate::<Architecture>::new(&gguf).unwrap();
    let options = Options::default();
    let footprint = estimate.footprint_of(&Spread::Single, &options, 1, &[46]).unwrap();
    let n_layer = model.shape.n_layer;
    let on_device: u64 = gguf
        .tensors()
        .iter()
        .filter(|t| t.dims.as_slice().len() == 2 && t.name != "token_embd.weight")
        .filter(|t| !t.name.starts_with(&format!("blk.{n_layer}.")))
        // The convolutions' taps are a few floats a channel, in the estimate's margin.
        .filter(|t| !t.name.ends_with("ssm_conv1d.weight"))
        .map(|t| gguf.data(t).len() as u64)
        .sum();
    assert!(
        footprint[0].weights >= on_device,
        "the estimate counts {} bytes of weights, the file's matrices on the device are {on_device}",
        footprint[0].weights
    );
}

/// T2, Qwen4-35B-A3B's widths with a dense feed-forward part (`Shape::dense_35b`, four
/// streams of rank 256, an indexer of four heads, the vocabulary of 248 320), written by
/// `q4synth` in a quantized type, on the dense pipeline against the reference on CUDA: a prompt
/// step and steps of one row, every logit within a few thousandths of the reference's and
/// every pick its best or a near tie.
#[test]
fn t2_runs_on_the_dense_pipeline_as_the_reference() {
    use ares_cuda::{CacheFormat, Segment};
    use ares_gpu::Cuda;
    use ares_model::dense::{DenseArchitecture, Harness, Options};
    use ares_model::qwen4exp::Architecture;
    let Some(device) = common::gpu::gpu() else { return };
    let Some(path) = std::env::var_os("ARES_TEST_QWEN4_T2").map(PathBuf::from) else {
        eprintln!("skipped: set ARES_TEST_QWEN4_T2 to T2's file (q4synth OUT dense-35b q4_k)");
        return;
    };
    let gguf = Gguf::open(&path).unwrap();
    let config = Architecture::config(&gguf).expect("a dense qwen4exp file");
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let tensors = Architecture::tensors(&gguf, &config).unwrap();
    let dense = Architecture::shape(&config);
    let opts = Options {
        kv: (CacheFormat::F16, CacheFormat::F16),
        max_rows: 8,
        logit_rows: 1,
        ..Options::default()
    };
    let mut harness =
        Harness::<Cuda, Architecture>::open(device, &dense, &tensors, &opts, 1, 256).unwrap();
    let tokens = Shape::dense_35b().tokens(12, 5);
    let mut state = SequenceState::new(&config);
    let (mut at, mut worst, mut behind_most) = (0usize, 0.0f64, 0.0f64);
    for n in [6usize, 1, 3, 1, 1] {
        let step = &tokens[at..at + n];
        let segment =
            [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: at as i32, direct: true }];
        let got = harness.step(&segment, step, &[n as u32 - 1]).unwrap();
        let window = reference.window(&state, step, LogitRows::Last).unwrap();
        let want = window.logits_of(n - 1).unwrap();
        let (error, behind_by) = (rel_rms(&got, want), behind(want, arg_max(&got)));
        eprintln!(
            "RES T2, {n} rows at {at}: logits within {error:.2e}, pick {behind_by:.3} behind"
        );
        worst = worst.max(error);
        behind_most = behind_most.max(behind_by);
        reference.commit(&mut state, &window, n).unwrap();
        at += n;
    }
    eprintln!(
        "RES T2 on the dense pipeline: logits within {worst:.2e}, picks {behind_most:.3} behind"
    );
    assert!(worst < 5e-2, "logits {worst:.2e} from the reference");
    assert!(behind_most < 0.13, "a pick {behind_most:.3} behind the reference's best");
}

/// The made-up dense Qwen4 the dense pipeline's tests run: T1 at sizes the kernels take.
fn dense_at_kernel_sizes(seed: u64) -> Synthetic {
    Synthetic { shape: Shape::small_dense_kernels(), ..Synthetic::small(seed) }
}

/// The dense Qwen4 through the runtime's executor (`dense::Session`) on one device, split by
/// layers over two and by tensors over two (Q10: every device with every stream mixer whole
/// and the whole indexer, a share of the heads and of the feed-forward units), whole and with
/// the prompt handed over in groups of eight rows: every placement picks the reference's most
/// likely token or a near tie of it, at every row of a prompt of 160 and of 30 tokens written
/// after it, past the indexer's dense limit of 131 cells (the rows from there on read the cells
/// the indexer selects, a group of a prompt handed over in groups each with its own lists). The
/// two cards exchange with peer access or through host memory, as the driver has it.
#[test]
fn the_dense_qwen4_picks_the_references_tokens_on_every_placement() {
    let (cuda, vulkan) = (common::gpu::enabled(), common::gpu::vulkan_enabled());
    if !cuda && !vulkan {
        return;
    }
    let model = dense_at_kernel_sizes(11);
    let path = dir().join("q4d-dense-session.gguf");
    std::fs::write(&path, model.bytes()).unwrap();
    let prompt = model.shape.tokens(160, 13);
    if cuda {
        picks_on_every_placement::<ares_cuda::Device>("T1", &path, &prompt, 30, 16, 8);
    }
    if vulkan {
        let label = "T1 on Vulkan";
        picks_on_every_placement::<ares_vulkan::Device>(label, &path, &prompt, 30, 16, 8);
    }
}

/// T2 (`ARES_TEST_QWEN4_T2`, as above) through the executor on every placement, split by
/// tensors over two devices among them (Q10): a prompt of 40 tokens in steps of 16 and 12
/// written after it, every pick the reference's best or a near tie.
#[test]
fn t2_picks_the_references_tokens_on_every_placement() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() || ares_cuda::device_count().unwrap_or(0) < 2 {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and have two CUDA devices to run this test");
        return;
    }
    let Some(path) = std::env::var_os("ARES_TEST_QWEN4_T2").map(PathBuf::from) else {
        eprintln!("skipped: set ARES_TEST_QWEN4_T2 to T2's file (q4synth OUT dense-35b q4_k)");
        return;
    };
    // T2 has no MTP block: no draft windows. Steps of 16 rows, in two groups where cut.
    picks_on_every_placement::<ares_cuda::Device>(
        "T2",
        &path,
        &Shape::dense_35b().tokens(40, 7),
        12,
        16,
        0,
    );
}

/// The placements of the dense pipeline's tests: one device; two by layers, whole and in groups
/// of eight rows; two by tensors, whole and in groups (where there are two devices, and on CUDA),
/// as (name, spread, ordinals, rows of a group).
fn placements<D: common::gpu::TestDevice>(
    label: &str,
) -> Vec<(&'static str, ares_model::dense::Spread, Vec<u32>, u32)> {
    use ares_cuda::{Device, Wait};
    use ares_model::dense::Spread;
    let mut placements = vec![("one device", Spread::Single, vec![0], 0)];
    if D::count() >= 2 {
        placements.push(("by layers", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], 0));
        placements.push(("by layers in groups", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], 8));
    }
    if D::count() >= 2 && D::TENSOR_SPLIT {
        placements.push(("by tensors", Spread::Tensor(vec![0.5, 0.5]), vec![0, 1], 0));
        placements.push(("by tensors in groups", Spread::Tensor(vec![0.5, 0.5]), vec![0, 1], 8));
        let route = ares_cuda::Route::between(&[
            Device::open(0, Wait::Block).unwrap(),
            Device::open(1, Wait::Block).unwrap(),
        ]);
        eprintln!("RES {label}: the two devices exchange by the route {route:?}");
    }
    placements
}

/// The cells of a sequence in the sessions of [`session_picks`]: two pages.
const SESSION_CELLS: u32 = 256;

/// The devices of `ordinals`.
fn devices_of<D: common::gpu::TestDevice>(ordinals: &[u32]) -> Vec<D> {
    ordinals.iter().map(|d| D::open(*d)).collect()
}

/// The picks of the model at `path` placed as `spread` on `devices` (prompts handed over in
/// groups of `pipeline_rows` rows) through the executor (`dense::Session`, one sequence): every
/// row of `prompt` in steps of `step` rows and `written` tokens written after it, with room for
/// draft windows of `window_rows` rows; with the K and V of the pages from `near` on in
/// page-locked host memory (`None`: every page in VRAM). Returns the picks and the text written.
#[allow(clippy::too_many_arguments)]
fn session_picks<D: ares_gpu::GpuDevice>(
    path: &Path,
    (spread, devices, pipeline_rows): (&ares_model::dense::Spread, Vec<D>, u32),
    prompt: &[u32],
    written: usize,
    step: u32,
    window_rows: u32,
    near: Option<u32>,
) -> (Vec<u32>, Vec<u32>)
where
    D::Gpu: ares_runtime::Backend,
{
    use ares_model::dense::{Dense, Options, Rows, Session, Wanted};
    use ares_model::qwen4exp::Architecture;
    let options = Options {
        max_rows: 16,
        logit_rows: 16,
        window_rows,
        pipeline_rows,
        // The session's pool: a sequence of two pages.
        pool_pages: SESSION_CELLS / 128,
        near_pages: near,
        ..Options::default()
    };
    let tokenizer = common::model::byte_tokenizer(None);
    let dense = Arc::new(
        Dense::<Architecture>::new(
            Gguf::open(path).unwrap(),
            tokenizer,
            "d",
            spread,
            options,
            SESSION_CELLS,
        )
        .unwrap(),
    );
    let mut session = Session::start(dense, devices, 1, SESSION_CELLS, 256 << 20).unwrap();
    let mut picks = Vec::new();
    let step = step as usize;
    for (i, chunk) in prompt.chunks(step).enumerate() {
        let rows = Rows {
            slot: 0,
            position: (i * step) as u32,
            tokens: chunk,
            direct: true,
            wanted: Wanted::All,
        };
        let got = session.step(&[rows]);
        let got = got.unwrap_or_else(|e| panic!("the step of rows from {}: {e}", i * step));
        picks.extend(got.iter().map(|p| p.token));
    }
    let mut text = prompt.to_vec();
    text.push(*picks.last().unwrap());
    while text.len() < prompt.len() + written {
        let rows = Rows {
            slot: 0,
            position: (text.len() - 1) as u32,
            tokens: &text[text.len() - 1..],
            direct: true,
            wanted: Wanted::Last,
        };
        let got = session.step(&[rows]);
        let pick =
            got.unwrap_or_else(|e| panic!("the step of row {}: {e}", text.len() - 1))[0].token;
        picks.push(pick);
        text.push(pick);
    }
    (picks, text)
}

/// Every placement of the model at `path` (one device; two by layers, whole and in groups;
/// two by tensors, whole and in groups) picks the reference's best or a near tie at every row
/// of `prompt` in steps of `step` rows and of `written` tokens written after it, with room for
/// draft windows of `window_rows` rows.
fn picks_on_every_placement<D: common::gpu::TestDevice>(
    label: &str,
    path: &Path,
    prompt: &[u32],
    written: usize,
    step: u32,
    window_rows: u32,
) {
    let gguf = Gguf::open(path).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    for (name, spread, ordinals, pipeline_rows) in placements::<D>(label) {
        let placed = (&spread, devices_of::<D>(&ordinals), pipeline_rows);
        let (picks, text) = session_picks(path, placed, prompt, written, step, window_rows, None);
        // Every pick against the reference's logits of its row, along the text written.
        let window =
            reference.window(&SequenceState::new(&config), &text[..text.len() - 1], LogitRows::All);
        let window = window.unwrap();
        let behinds: Vec<f64> = (0..picks.len())
            .map(|row| behind(window.logits_of(row).unwrap(), picks[row]))
            .collect();
        let worst = behinds.iter().copied().fold(0.0f64, f64::max);
        let first = behinds.iter().position(|b| *b >= 0.13);
        eprintln!(
            "RES dense Qwen4 {label} {name}: {} picks, the furthest {worst:.3} of the RMS behind \
             (the first past 0.13 at row {first:?})",
            picks.len()
        );
        assert!(worst < 0.13, "{label} {name}: a pick {worst:.3} of the RMS behind the best");
    }
}

/// K and V in RAM for the dense pipeline (Q9 of `docs/dev/architecture/pipelines.md`): the dense
/// Qwen4 with the K and V of its second page in page-locked host memory (`Options::near_pages`
/// of 1, the far pools of `blocks/far.rs` locked before each step by `Model::before_step`) picks
/// the same tokens as with every page in VRAM, bit for bit, on every placement ([`placements`]),
/// at every row of a prompt of 160 tokens and of 30 written after it: the rows from cell 128 on
/// write their K and V there and every row from there reads them, past the indexer's dense limit
/// of 131 cells from the device-made lists. The attention reads the same bytes from either pool.
/// The made-up model's MTP block follows the rows into its own far pool.
#[test]
fn the_dense_qwen4_picks_the_same_tokens_with_its_k_and_v_in_ram_on_every_placement() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run this test");
        return;
    }
    let model = dense_at_kernel_sizes(11);
    let path = dir().join("q4d-dense-far.gguf");
    std::fs::write(&path, model.bytes()).unwrap();
    let prompt = model.shape.tokens(160, 13);
    for (name, spread, ordinals, pipeline_rows) in placements::<ares_cuda::Device>("T1 far") {
        let placed = || (&spread, devices_of::<ares_cuda::Device>(&ordinals), pipeline_rows);
        let (vram, _) = session_picks(&path, placed(), &prompt, 30, 16, 8, None);
        let (ram, _) = session_picks(&path, placed(), &prompt, 30, 16, 8, Some(1));
        let first = vram.iter().zip(&ram).position(|(a, b)| a != b);
        eprintln!(
            "RES dense Qwen4 T1 {name}: {} picks with the K and V of page 1 in RAM, the first \
             that differs from all in VRAM at {first:?}",
            ram.len()
        );
        assert_eq!(vram, ram, "{name}: K and V in RAM changed a pick");
    }
}

/// [`the_dense_qwen4_picks_the_same_tokens_with_its_k_and_v_in_ram_on_every_placement`] on one
/// Vulkan device and on two split by layers: the far pools of `blocks/far.rs` in host memory the device imports, read by
/// the attention's shaders.
#[test]
fn the_dense_qwen4_picks_the_same_tokens_with_its_k_and_v_in_ram_on_vulkan() {
    if !common::gpu::vulkan_enabled() {
        return;
    }
    let model = dense_at_kernel_sizes(11);
    let path = dir().join("q4d-dense-far-vulkan.gguf");
    std::fs::write(&path, model.bytes()).unwrap();
    let prompt = model.shape.tokens(160, 13);
    let far = "T1 far on Vulkan";
    for (name, spread, ordinals, pipeline_rows) in placements::<ares_vulkan::Device>(far) {
        let placed = || (&spread, devices_of::<ares_vulkan::Device>(&ordinals), pipeline_rows);
        let (vram, _) = session_picks(&path, placed(), &prompt, 30, 16, 8, None);
        let (ram, _) = session_picks(&path, placed(), &prompt, 30, 16, 8, Some(1));
        let first = vram.iter().zip(&ram).position(|(a, b)| a != b);
        eprintln!(
            "RES dense Qwen4 T1 on Vulkan, {name}: {} picks with the K and V of page 1 in RAM, \
             the first that differs from all in VRAM at {first:?}",
            ram.len()
        );
        assert_eq!(vram, ram, "{name}: K and V in RAM changed a pick on Vulkan");
    }
}

/// #321: images on a dense Qwen4. An image's rows on the dense pipeline (`dense::Harness`, the
/// rows copied over the gathered ones as the runtime's image stage is, into every stream) at the
/// rotary positions an image takes (`Spans::rotary`: the image's rows `(p, p + j / nx, p + j %
/// nx)`, the text after it `max(nx, ny)` on), against the CPU reference given the same rows and
/// positions, on the made-up dense Qwen4 at the kernels' sizes; then rows of text one at a time.
/// The reference with the rows at their cells is far enough away for the test to tell.
#[test]
fn the_dense_qwen4_reads_an_images_rows_at_their_rotary_positions_as_the_reference() {
    use ares_cuda::{CacheFormat, Precision, Segment};
    use ares_model::dense::{DenseArchitecture, Harness, Options};
    use ares_model::qwen4exp::{Architecture, Inputs};
    use ares_runtime::{ImageInput, ImageSpan, Spans};
    let Some(device) = common::gpu::gpu() else { return };
    let model = dense_at_kernel_sizes(5);
    let gguf = open("dense-image", &model.bytes());
    let config = Architecture::config(&gguf).expect("a dense qwen4exp file");
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let tensors = Architecture::tensors(&gguf, &config).unwrap();
    let dense = Architecture::shape(&config);
    // Text, an image of 4 x 3 rows, text; the image's rows are made of two token embeddings
    // each, so that their size is a token's.
    let (nx, ny, first) = (4u32, 3u32, 6u32);
    let text = model.shape.tokens(14, 3);
    let mut tokens = text[..first as usize].to_vec();
    tokens.extend(std::iter::repeat_n(9, (nx * ny) as usize));
    tokens.extend_from_slice(&text[first as usize..]);
    let n = tokens.len();
    let embedding = |t: u32| {
        let mut row = vec![0.0f32; config.n_embd];
        weights.token_embd.decode_row(t as usize, &mut row);
        row
    };
    let image_rows: Vec<(u32, Vec<f32>)> = (0..nx * ny)
        .map(|j| {
            let (a, b) = (embedding(10 + 3 * j % 80), embedding(12 + 7 * j % 78));
            (first + j, a.iter().zip(&b).map(|(x, y)| 0.7 * x + 0.9 * y).collect())
        })
        .collect();
    let spans = Spans::new(vec![ImageSpan {
        first,
        image: Arc::new(ImageInput {
            name: [3; 32],
            width: nx * 32,
            height: ny * 32,
            pixels: Vec::new(),
            nx,
            ny,
            positions: ares_runtime::ImagePositions::Grid,
        }),
    }]);
    let after = model.shape.tokens(6, 11);
    let rotary3: Vec<[usize; 3]> =
        (0..(n + after.len()) as u32).map(|cell| spans.rotary(cell).map(|p| p as usize)).collect();
    let rotary4: Vec<[i32; 4]> =
        rotary3.iter().map(|[t, h, w]| [*t as i32, *h as i32, *w as i32, 0]).collect();
    let (p, last) = (first as usize, first as usize + 5);
    assert_eq!(rotary3[last], [p, p + 1, p + 1], "row 5 of 4 x 3: (p, p + 1, p + 1)");

    // The reference: the prompt in one window, then rows of text one at a time.
    let inputs = Inputs {
        rows: image_rows.iter().map(|(r, v)| (*r as usize, v.clone())).collect(),
        rotary: Some(rotary3[..n].to_vec()),
    };
    let mut state = SequenceState::new(&config);
    let window = reference.window_with(&state, &tokens, &inputs, LogitRows::All).unwrap();
    reference.commit(&mut state, &window, n).unwrap();
    let mut want: Vec<Vec<f32>> = (0..n).map(|r| window.logits_of(r).unwrap().to_vec()).collect();
    for (i, token) in after.iter().enumerate() {
        let one = Inputs { rows: Vec::new(), rotary: Some(vec![rotary3[n + i]]) };
        let window = reference.window_with(&state, &[*token], &one, LogitRows::All).unwrap();
        reference.commit(&mut state, &window, 1).unwrap();
        want.push(window.logits_of(0).unwrap().to_vec());
    }
    // Without the positions the image's rows and the text after it are elsewhere.
    let plain = Inputs { rows: inputs.rows.clone(), rotary: None };
    let window = reference
        .window_with(&SequenceState::new(&config), &tokens, &plain, LogitRows::All)
        .unwrap();
    let moved =
        (0..n).map(|r| rel_rms(window.logits_of(r).unwrap(), &want[r])).fold(0.0f64, f64::max);

    let opts = Options {
        precision: Precision::Exact,
        kv: (CacheFormat::F16, CacheFormat::F16),
        max_rows: 32,
        logit_rows: 32,
        window_rows: 8,
        ..Options::default()
    };
    let mut harness =
        Harness::<ares_gpu::Cuda, Architecture>::open(device, &dense, &tensors, &opts, 1, 256)
            .unwrap();
    let all: Vec<u32> = (0..n as u32).collect();
    let segment = [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct: true }];
    let got = harness.step_with(&segment, &tokens, Some(&rotary4[..n]), &image_rows, &all).unwrap();
    let vocab = got.len() / n;
    let mut worst = 0.0f64;
    for (r, want) in want.iter().enumerate().take(n) {
        worst = worst.max(rel_rms(&got[r * vocab..(r + 1) * vocab], want));
    }
    for (i, token) in after.iter().enumerate() {
        let cell = n + i;
        let one = [Segment { row0: 0, n_rows: 1, slot: 0, pos0: cell as i32, direct: true }];
        let got =
            harness.step_with(&one, &[*token], Some(&rotary4[cell..cell + 1]), &[], &[0]).unwrap();
        worst = worst.max(rel_rms(&got, &want[cell]));
    }
    eprintln!(
        "RES dense Qwen4 image rows at their rotary positions: logits within {worst:.2e} of the \
         reference; the reference with the rows at their cells is up to {moved:.2e} away"
    );
    assert!(worst < 2e-2, "{worst}");
    assert!(moved > 3.0 * worst, "the positions should matter: {moved} against {worst}");
}
