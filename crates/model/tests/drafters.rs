//! A drafter written smaller (`drafters.rs`), on made-up models: what is written, that the model's
//! loader takes it, and that the CPU reference drafts with it nearly what it drafts with the source.
//!
//! On real files, none of which is needed: the MTP block of `ARES_TEST_QWEN38_27B` is written and
//! compared, and so is the drafter of `ARES_TEST_DFLASH_27B` and the block of
//! `ARES_TEST_FLASH_NEXT_MTP_SOURCE` (a file of Flash-Next's block in many bits).

mod common;

use std::path::Path;
use std::sync::atomic::AtomicBool;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::drafters::{About, Error, Full, Kind, Level, Work, is_written};
use ares_model::qwen4exp::synthetic::Synthetic;
use ares_model::{dflash, qwen4exp, qwen35};
use common::{Spec, Synth, TempDir};

fn about() -> About {
    About { model: "0123456789abcdef".to_owned(), source: "fedcba987654".to_owned() }
}

fn work(stop: &AtomicBool) -> Work<'_> {
    Work { threads: 3, begins: &|| {}, stop }
}

/// The drafter of `gguf` written to `path`.
fn write(gguf: &Gguf, level: Level, path: &Path) -> Gguf {
    let full = Full::of(gguf).expect("a drafter");
    let stop = AtomicBool::new(false);
    let written = full.write(level, &about(), path, work(&stop)).unwrap();
    assert_eq!(written.bytes, full.bytes_at(level));
    assert!(written.error < 1.0, "{written:?}");
    let file = Gguf::open(path).unwrap();
    assert!(is_written(&file, level, &about()));
    file
}

fn ty(gguf: &Gguf, name: &str) -> GgmlType {
    gguf.tensor(name).unwrap_or_else(|| panic!("no tensor {name}")).ty
}

/// The L2 distance of `a` from `b`, relative to `b`.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let square = |x: f32, y: f32| (f64::from(x) - f64::from(y)).powi(2);
    let off: f64 = a.iter().zip(b).map(|(x, y)| square(*x, *y)).sum();
    let all: f64 = b.iter().map(|y| square(*y, 0.0)).sum();
    (off / all).sqrt()
}

/// A dense model whose rows hold whole blocks of the K-quants, but for the heads' 128 values.
fn dense(block: bool) -> Synth {
    let shape = Spec { n_embd: 256, n_ff: 512, n_vocab: 128, ..Spec::default() };
    Synth::new(Spec { nextn: block, matrix_type: GgmlType::Q8_0, ..shape })
}

/// The block of `model` as unsloth's file of the 27B has it: of the model's architecture, with a copy
/// of the embedding, the head and the last norm.
fn alone(model: &Gguf) -> GgufBuilder {
    let mut file = GgufBuilder::new();
    for (key, ty, bytes) in model.raw_metadata() {
        file = file.raw(key, ty, bytes);
    }
    for tensor in model.tensors() {
        if !tensor.name.starts_with("blk.") || tensor.name.starts_with("blk.8.") {
            let data = model.data(tensor).to_vec();
            file = file.tensor(&tensor.name, tensor.dims.as_slice(), tensor.ty, data);
        }
    }
    file
}

#[test]
fn a_dense_models_block_is_written_smaller_from_every_form_of_it() {
    let dir = TempDir::new("drafters-dense");
    let model = Gguf::open(dir.file("model.gguf", &dense(true).builder().build())).unwrap();
    let config = qwen35::Config::from_gguf(&model).unwrap();
    assert_eq!(config.n_layer, 8, "the block is layer 8");
    let file = Gguf::open(dir.file("alone.gguf", &alone(&model).build())).unwrap();
    assert!(qwen35::is_mtp_file(&file) && !qwen35::is_mtp_file(&model));

    use GgmlType::{F32, Q2_0, Q2_K, Q4_0, Q4_K};
    for (source, name) in [(&model, "in-model"), (&file, "alone")] {
        let full = Full::of(source).unwrap();
        assert_eq!(full.kind(), Kind::Mtp);
        assert!(full.bytes_at(Level::Q2) < full.bytes_at(Level::Q4));
        assert!(full.bytes_at(Level::Q4) < full.bytes());
        for (level, k, small) in [(Level::Q4, Q4_K, Q4_0), (Level::Q2, Q2_K, Q2_0)] {
            let path = dir.path().join(format!("{name}-{}.gguf", level.name()));
            let written = write(source, level, &path);
            assert_eq!(written.architecture(), Some("qwen35-mtp"));
            assert!(qwen35::is_mtp_file(&written));
            assert!(written.tensors().iter().all(|t| t.name.starts_with("blk.8.")));
            for matrix in ["attn_q", "ffn_gate", "ffn_up", "ffn_down", "nextn.eh_proj"] {
                assert_eq!(ty(&written, &format!("blk.8.{matrix}.weight")), k, "{matrix}");
            }
            // 128 values a row: no whole block of a K-quant.
            assert_eq!(ty(&written, "blk.8.attn_output.weight"), small);
            assert_eq!(ty(&written, "blk.8.attn_norm.weight"), F32);

            // The loader takes it, and it stands for the model's own block.
            let weights = qwen35::Weights::load(&model, &config).unwrap();
            let smaller = weights.clone().with_mtp_file(&written, &config).unwrap();
            assert_eq!(smaller.nextn.as_ref().unwrap().eh_proj.ty(), k);
            let (tokens, hidden) = hidden_rows(&config, &weights);
            let rows = |weights: &qwen35::Weights<'_>| {
                let reference = qwen35::Reference::new(&config, weights).threads(2);
                let state = qwen35::MtpState::new();
                reference.mtp_rows(&state, &tokens, &hidden, true).unwrap().hidden
            };
            let off = rel(&rows(&smaller), &rows(&weights));
            println!("{name}, {}: the block's rows are off by {off:.3}", level.name());
            let most = if level == Level::Q4 { 0.2 } else { 0.7 };
            assert!(off > 0.0 && off < most, "{name} {level:?}: {off}");
            // Nothing is left to make smaller in it.
            assert_eq!(Full::of(&written).unwrap().bytes_at(level), written_bytes(&written));
        }
    }
    // A model without the block has none, and the file of one is taken as it is too.
    let plain = Gguf::open(dir.file("plain.gguf", &dense(false).builder().build())).unwrap();
    assert!(Full::of(&plain).is_none());
    let config = qwen35::Config::from_gguf(&plain).unwrap();
    let weights = qwen35::Weights::load(&plain, &config).unwrap();
    assert!(weights.clone().with_mtp_file(&file, &config).unwrap().nextn.is_some());
    let error = weights.with_mtp_file(&model, &config).unwrap_err().to_string();
    assert!(error.contains("is no MTP block of a qwen35 model"), "{error}");
}

fn written_bytes(gguf: &Gguf) -> u64 {
    gguf.tensors().iter().map(|t| t.size).sum()
}

/// Tokens, and the hidden state of the position before each.
fn hidden_rows(c: &qwen35::Config, weights: &qwen35::Weights<'_>) -> (Vec<u32>, Vec<f32>) {
    let reference = qwen35::Reference::new(c, weights).threads(2);
    let tokens: Vec<u32> = (0..8).map(|i| ((i * 37 + 11) % c.n_vocab) as u32).collect();
    let mut state = qwen35::SequenceState::new(c);
    let window = reference.forward(&mut state, &tokens, qwen35::LogitRows::All).unwrap();
    let mut hidden = vec![0.0f32; c.n_embd];
    hidden.extend_from_slice(&window.final_norm[..(tokens.len() - 1) * c.n_embd]);
    (tokens, hidden)
}

#[test]
fn a_mixtures_block_is_written_with_its_experts_alone_smaller() {
    let dir = TempDir::new("drafters-mixture");
    let mut model = Synthetic::small(21);
    (model.shape.n_embd, model.shape.expert_ff) = (256, 64);
    let trunk = Gguf::open(dir.file("model.gguf", &model.bytes())).unwrap();
    let config = qwen4exp::Config::from_gguf(&trunk).unwrap();
    let weights = qwen4exp::Weights::load(&trunk, &config).unwrap();
    let reference = qwen4exp::Reference::new(&config, &weights).threads(2);
    let tokens = model.shape.tokens(8, 5);
    let trunk_out = reference
        .window(&qwen4exp::SequenceState::new(&config), &tokens[..7], qwen4exp::LogitRows::None)
        .unwrap()
        .trunk_out;
    let drafts = |file: &Gguf| {
        let head = qwen4exp::MtpWeights::load(file, &config).unwrap();
        let none = qwen4exp::MtpState::new();
        let rows = qwen4exp::LogitRows::None;
        reference.draft_window(&head, &none, &trunk_out, &tokens[1..], rows).unwrap().out
    };

    use GgmlType::{Q2_0, Q4_0, Q4_K, Q8_0};
    let experts = Some((Q8_0, Q8_0));
    let in_model = model.bytes_with_mtp((Q8_0, Q8_0));
    for (bytes, name) in [
        (model.draft_bytes_named(experts, true), "named"),
        (model.draft_bytes(experts), "packed"),
        (in_model, "in-model"),
    ] {
        let source = Gguf::open(dir.file(&format!("{name}.gguf"), &bytes)).unwrap();
        let full = Full::of(&source).unwrap();
        assert_eq!(full.bytes(), qwen4exp::MtpWeights::file_bytes(&source), "{name}");
        for (level, gate, down) in [(Level::Q4, Q4_K, Q4_0), (Level::Q2, Q2_0, Q2_0)] {
            let path = dir.path().join(format!("{name}-{}.gguf", level.name()));
            let written = write(&source, level, &path);
            assert!(qwen4exp::MtpWeights::is_block_file(&written), "{name}");
            let head = qwen4exp::MtpWeights::load(&written, &config).unwrap();
            let moe = &head.layer.moe;
            assert_eq!((moe.gate.ty(), moe.up.ty(), moe.down.ty()), (gate, gate, down), "{name}");
            for tensor in written.tensors() {
                let before = source.tensor(&tensor.name).unwrap();
                let expert = tensor.name.contains("_exps") || tensor.name.contains(".experts.");
                assert_eq!(tensor.ty != before.ty, expert, "{name}: {}", tensor.name);
                assert!(expert || written.data(tensor) == source.data(before));
            }
            let off = rel(&drafts(&written), &drafts(&source));
            println!("{name}, {}: the block's rows are off by {off:.3}", level.name());
            let most = if level == Level::Q4 { 0.1 } else { 0.5 };
            assert!(off > 0.0 && off < most, "{name} {level:?}: {off}");
        }
    }
    assert!(Full::of(&trunk).is_none(), "a model file without the block");
}

/// A DFlash drafter of a model of width 256, its matrices normal numbers in Q8_0.
fn small_dflash() -> GgufBuilder {
    let (d, ff, heads, head, rank, vocab) = (256u64, 512u64, 4u64, 64u64, 256u64, 96u64);
    let key = |what: &str| format!("dflash.{what}");
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut values = |n: u64| -> Vec<f32> {
        let mut normal = || {
            let mut unit = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (unit(), unit());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        };
        (0..n).map(|_| (normal() * 0.05) as f32).collect()
    };
    let words: Vec<String> = (0..vocab).map(|i| format!("w{i}")).collect();
    let mut file = GgufBuilder::new()
        .str("general.architecture", "dflash")
        .str("general.license", "apache-2.0")
        .u32(&key("block_count"), 1)
        .u32(&key("context_length"), 4096)
        .u32(&key("embedding_length"), d as u32)
        .u32(&key("feed_forward_length"), ff as u32)
        .u32(&key("attention.head_count"), heads as u32)
        .u32(&key("attention.head_count_kv"), 2)
        .bool(&key("attention.causal"), false)
        .f32(&key("rope.freq_base"), 10000.0)
        .f32(&key("attention.layer_norm_rms_epsilon"), 1e-6)
        .u32(&key("attention.key_length"), head as u32)
        .u32(&key("attention.value_length"), head as u32)
        .u32(&key("block_size"), 4)
        .u32(&key("conv_kernel_size"), 2)
        .u32(&key("conv_group_size"), 16)
        .u32(&key("selector_rank"), rank as u32)
        .u32(&key("selector_top_k"), 4)
        .u32_array(&key("target_layers"), &[1, 3])
        .u32(&key("attention.sliding_window"), 64)
        .bool_array(&key("attention.sliding_window_pattern"), &[true])
        .str_array("tokenizer.ggml.tokens", &words)
        .str_array("tokenizer.ggml.merges", &["a b", "c d"])
        .str("tokenizer.chat_template", "{{ messages }}")
        .u32("tokenizer.ggml.mask_token_id", 3);
    let conv = d / 16 * 2 * 2;
    for (name, columns, rows) in [
        ("fc.weight", 2 * d, d),
        ("selector_hidden.weight", d, rank),
        ("selector_successor.weight", rank, vocab),
        ("selector_predecessor.weight", rank, vocab),
        ("blk.0.attn_conv_proj.weight", d, conv),
        ("blk.0.attn_q.weight", d, heads * head),
        ("blk.0.attn_k.weight", d, 2 * head),
        ("blk.0.attn_v.weight", d, 2 * head),
        ("blk.0.attn_output.weight", heads * head, d),
        ("blk.0.ffn_conv_proj.weight", d, conv),
        ("blk.0.ffn_gate.weight", d, ff),
        ("blk.0.ffn_up.weight", d, ff),
        ("blk.0.ffn_down.weight", ff, d),
    ] {
        let mut data = vec![0; GgmlType::Q8_0.bytes_for(columns * rows).unwrap() as usize];
        ares_quant::quantize(GgmlType::Q8_0, &values(columns * rows), &mut data).unwrap();
        file = file.tensor(name, &[columns, rows], GgmlType::Q8_0, data);
    }
    for (name, dims) in [
        ("enc.output_norm.weight", vec![d]),
        ("output_norm.weight", vec![d]),
        ("blk.0.attn_norm.weight", vec![d]),
        ("blk.0.ffn_norm.weight", vec![d]),
        ("blk.0.attn_q_norm.weight", vec![head]),
        ("blk.0.attn_k_norm.weight", vec![head]),
        ("blk.0.attn_conv_base", vec![d, 2, 2]),
        ("blk.0.ffn_conv_base", vec![d, 2, 2]),
    ] {
        let ones: Vec<f32> = values(dims.iter().product()).iter().map(|v| 1.0 + v).collect();
        file = file.tensor_f32(name, &dims, &ones);
    }
    file
}

#[test]
fn a_dflash_drafter_is_written_with_every_matrix_smaller() {
    let dir = TempDir::new("drafters-dflash");
    let source = Gguf::open(dir.file("dflash.gguf", &small_dflash().build())).unwrap();
    let shape = dflash::Config::from_gguf(&source).unwrap();
    let full = Full::of(&source).unwrap();
    assert_eq!(full.kind(), Kind::Dflash);
    assert!(Full::mtp(&source).is_none());
    for (level, k) in [(Level::Q4, GgmlType::Q4_K), (Level::Q2, GgmlType::Q2_K)] {
        let path = dir.path().join(format!("{}.gguf", level.name()));
        let written = write(&source, level, &path);
        // The same drafter, by its own loader: it refuses a key or a tensor it does not know.
        let file = dflash::File::open(&path).unwrap();
        assert_eq!(file.config, shape);
        let weights = file.weights().unwrap();
        assert!(weights.matrices().iter().all(|m| m.ty() == k));
        assert_eq!(file.bytes(), full.bytes_at(level));
        assert_eq!(written.str("general.license"), Some("apache-2.0"));
        assert!(written.get("tokenizer.chat_template").is_none());
        assert!(written.get("tokenizer.ggml.merges").is_none());
        assert_eq!(Full::of(&written).unwrap().bytes_at(level), written_bytes(&written));
        // Written again from what was written: what it says of itself is there once.
        if level == Level::Q4 {
            let again = write(&written, Level::Q2, &dir.path().join("again.gguf"));
            assert!(!is_written(&again, Level::Q4, &about()));
        }
    }
}

#[test]
fn what_is_not_the_drafter_is_not_written() {
    let dir = TempDir::new("drafters-wrong");
    let model = Gguf::open(dir.file("model.gguf", &dense(true).builder().build())).unwrap();
    let full = Full::of(&model).unwrap();
    let path = dir.path().join("q4.gguf");
    let nothing = || {
        let names = std::fs::read_dir(dir.path()).unwrap();
        names.filter(|entry| entry.as_ref().unwrap().file_name() != "model.gguf").count() == 0
    };
    let stop = AtomicBool::new(true);
    let error = full.write(Level::Q4, &about(), &path, work(&stop)).unwrap_err();
    assert!(matches!(error, Error::Stopped), "{error}");
    assert!(nothing());
    // A directory that is not there.
    let stop = AtomicBool::new(false);
    let nowhere = dir.path().join("nowhere").join("q4.gguf");
    let error = full.write(Level::Q4, &about(), &nowhere, work(&stop)).unwrap_err();
    assert!(matches!(error, Error::Io(_)), "{error}");

    // Values that are none: they have no four bits, which the check of the file finds.
    let wrong = TempDir::new("drafters-nan");
    let mut synth = dense(true);
    synth.spec.matrix_type = GgmlType::F32;
    for tensor in &mut synth.tensors {
        tensor.ty = GgmlType::F32;
        if tensor.name == "blk.8.ffn_up.weight" {
            tensor.values.fill(f32::NAN);
        }
    }
    let model = Gguf::open(wrong.file("model.gguf", &synth.builder().build())).unwrap();
    let path = wrong.path().join("q2.gguf");
    let error =
        Full::of(&model).unwrap().write(Level::Q2, &about(), &path, work(&stop)).unwrap_err();
    assert!(matches!(&error, Error::Wrong(why) if why.contains("ffn_up")), "{error}");
    assert_eq!(std::fs::read_dir(wrong.path()).unwrap().count(), 1);
}

#[test]
fn a_written_drafter_is_of_one_model_one_source_and_one_level() {
    let dir = TempDir::new("drafters-about");
    let model = Gguf::open(dir.file("model.gguf", &dense(true).builder().build())).unwrap();
    let written = write(&model, Level::Q2, &dir.path().join("q2.gguf"));
    let other = |change: fn(&mut About)| {
        let mut about = about();
        change(&mut about);
        is_written(&written, Level::Q2, &about)
    };
    assert!(other(|_| {}));
    assert!(!other(|about| about.model.push('0')));
    assert!(!other(|about| about.source.clear()));
    assert!(!is_written(&written, Level::Q4, &about()));
    assert!(!is_written(&model, Level::Q2, &about()));

    // The fingerprint is the file's, wherever it lies, and another's is another.
    let copy = Gguf::open(dir.file("copy.gguf", &dense(true).builder().build())).unwrap();
    let print = ares_model::files::fingerprint;
    assert_eq!(print(&model), print(&copy));
    assert_eq!(print(&model).len(), 16);
    assert_ne!(print(&model), print(&written));
}

/// A real file of a drafter, when its variable names one: written in both levels, with the time and
/// the error.
fn real(variable: &str, least: [f64; 2]) {
    let Some(path) = std::env::var_os(variable) else {
        eprintln!("skipped: set {variable} to run this test on that file");
        return;
    };
    let dir = TempDir::new("drafters-real");
    let source = Gguf::open(&path).unwrap();
    let full = Full::of(&source).expect("a drafter");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for (level, least) in Level::ALL.into_iter().zip(least) {
        let stop = AtomicBool::new(false);
        let path = dir.path().join(format!("{}.gguf", level.name()));
        let work = Work { threads, begins: &|| {}, stop: &stop };
        let written = full.write(level, &about(), &path, work).unwrap();
        println!(
            "{variable}, {}: {:.0} MiB of {:.0} MiB in {:.1} s with {threads} threads, off by {:.3}",
            level.name(),
            written.bytes as f64 / f64::from(1 << 20),
            full.bytes() as f64 / f64::from(1 << 20),
            written.seconds,
            written.error,
        );
        assert!(written.error < least, "{written:?}");
    }
}

#[test]
fn the_real_drafters_are_written_smaller() {
    real("ARES_TEST_QWEN38_27B", [0.12, 0.45]);
    real("ARES_TEST_DFLASH_27B", [0.12, 0.45]);
    real("ARES_TEST_FLASH_NEXT_MTP_SOURCE", [0.15, 0.6]);
}
