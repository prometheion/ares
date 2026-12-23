//! The `ares` binary and a `qwen4exp` model file, as far as that needs no
//! GPU: the options that mean nothing for a mixture of experts, and the
//! numbers that cannot work, are refused by name before a device is touched.
//! `tests/real_flash_next.rs` serves the real model.

use std::path::PathBuf;
use std::process::Output;
use std::sync::LazyLock;

use ares_core::GgmlType;
use ares_model::qwen4exp::synthetic::{Shape, Synthetic, Types};

mod common;

/// A made-up model of the architecture at sizes the kernels take.
fn made_up() -> Synthetic {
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
        ..Shape::small()
    };
    Synthetic { shape, seed: 1, types: Types::Shipped, lazy_type: None }
}

/// A small model of the architecture, in a file of its own. The tests run at
/// once and share it, so it is written once.
fn model() -> &'static PathBuf {
    static PATH: LazyLock<PathBuf> = LazyLock::new(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("qwen4exp-binary");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("made.gguf");
        std::fs::write(&path, made_up().bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0))
            .unwrap();
        path
    });
    &PATH
}

fn ares(args: &[&str]) -> Output {
    common::process::ares()
        .args(["--port", "0", "--model", model().to_str().unwrap()])
        .args(args)
        .output()
        .unwrap()
}

/// Runs `ares` with `args` and checks that it stopped with an error that
/// names `option`.
fn refuses(args: &[&str], option: &str) -> String {
    let output = ares(args);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
    assert!(stderr.contains(option), "{args:?} should name {option}: {stderr}");
    assert!(!stderr.contains("listening"), "{args:?}: nothing is served: {stderr}");
    stderr
}

#[test]
fn the_file_is_recognised_as_a_model_the_build_runs() {
    // The architecture is known: whatever stops the start, it is not that.
    let stderr = refuses(&["--shares", "0.5,0.5"], "--shares");
    assert!(stderr.contains(r#"architecture="qwen4exp""#), "{stderr}");
    assert!(!stderr.contains("has no implementation"), "{stderr}");
}

/// A dense `qwen4exp` file (Qwen4-27B's kind, `docs/dev/studies/qwen4-dense.md`) goes to the
/// dense pipeline's load, by the file (Q8 of `docs/dev/architecture/pipelines.md`), which
/// refuses by name what its builder does not run before a device is touched (its MTP block
/// drafts since chunk G2).
#[test]
fn a_dense_file_of_the_architecture_goes_to_the_dense_load_which_refuses_by_name() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("qwen4exp-binary");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("dense.gguf");
    let model = Synthetic { shape: Shape { ngram: None, ..Shape::small_dense() }, ..made_up() };
    std::fs::write(&path, model.bytes_merged(None, true)).unwrap();
    let path = path.to_str().unwrap();
    let refused = |args: &[&str], why: &str| {
        let output = common::process::ares()
            .args(["--port", "0", "--model", path])
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(why), "{args:?} should say {why:?}: {stderr}");
        assert!(!stderr.contains("listening"), "{args:?}: nothing is served: {stderr}");
        assert!(!stderr.contains("dense pipeline does not run it"), "{stderr}");
        stderr
    };
    // The dense load's check names its kind of model (its MTP block drafts since chunk G2, so
    // `--drafters mtp` is no longer refused here). It reads images since #321: the file named
    // by `--mmproj` is opened and checked as a projector.
    let stderr = refused(&["--mmproj", path], "the file is not a projector");
    assert!(!stderr.contains("takes no image tower"), "{stderr}");
    refused(&["--expert-prune", "similar:8"], "it has no mixture of experts");
}

#[test]
fn options_that_mean_nothing_for_a_mixture_of_experts_are_refused_by_name() {
    let stderr = refuses(&["--shares", "0.5,0.5"], "--shares");
    assert!(stderr.contains("--split"), "it says what to use instead: {stderr}");
    // Without a model drafter nothing speculates: a draft vocabulary would
    // order the head for no drafter, and a window would be room for nothing.
    let stderr = refuses(&["--draft-vocab", "tokens.txt"], "--draft-vocab");
    assert!(stderr.contains("without a model drafter"), "{stderr}");
    refuses(&["--window", "8"], "--window");
    // This model file carries no MTP block: `--drafters mtp` names the block
    // of the model file, and a file of the block is named by its path.
    let stderr = refuses(&["--drafters", "mtp"], "--drafters mtp");
    assert!(stderr.contains("carries no MTP block"), "{stderr}");
}

#[test]
fn the_model_drafts_with_one_mtp_block_and_one_dflash_drafter_at_most() {
    let block = mtp_file().to_str().unwrap();
    // Two files of an MTP block are two blocks.
    let copy = model().with_file_name("made-draft-copy.gguf");
    std::fs::copy(mtp_file(), &copy).unwrap();
    let two = format!("{block},{}", copy.display());
    let stderr = refuses(&["--drafters", &two], "--drafters");
    assert!(stderr.contains("one MTP block and one DFlash drafter at most"), "{stderr}");
    // `mtp` names the block of the model file, and a file names another one.
    let stderr = refuses(&["--drafters", &format!("mtp,{block}")], "--drafters");
    assert!(stderr.contains("the model drafts with one"), "{stderr}");
}

#[test]
fn rows_that_do_not_fit_a_step_are_refused_with_the_option_that_makes_them() {
    let stderr = refuses(&["--parallel", "9"], "--parallel");
    assert!(stderr.contains("8 rows"), "{stderr}");
}

/// The file of a made-up MTP block for the made-up model.
fn mtp_file() -> &'static PathBuf {
    static PATH: LazyLock<PathBuf> = LazyLock::new(|| {
        let path = model().with_file_name("made-draft.gguf");
        std::fs::write(&path, made_up().draft_bytes(Some((GgmlType::IQ2_S, GgmlType::Q2_0))))
            .unwrap();
        path
    });
    &PATH
}

#[test]
fn a_drafter_that_is_no_mtp_block_of_the_model_is_refused_by_name() {
    // A model is no MTP block.
    let itself = model().to_str().unwrap();
    let stderr = refuses(&["--drafters", itself], "--drafters");
    assert!(stderr.contains("qwen4exp-mtp"), "it says what a block's file is: {stderr}");
    refuses(&["--drafters", "/nowhere/block.gguf"], "/nowhere/block.gguf");
    // A block of another shape is no block of this model.
    let mut other = made_up();
    other.shape.shared_ff = 32;
    let path = model().with_file_name("other-draft.gguf");
    std::fs::write(&path, other.draft_bytes(Some((GgmlType::IQ2_S, GgmlType::Q2_0)))).unwrap();
    let stderr = refuses(&["--drafters", path.to_str().unwrap()], "--drafters");
    assert!(stderr.contains("shared_expert"), "it names the tensor: {stderr}");
}

#[test]
fn a_file_of_the_block_under_the_forks_names_is_taken_as_the_block() {
    // The model's own MTP files (`mtp-<model>-*.gguf`, made by llama.cpp's
    // converter) are of the model's architecture with the block as the layer
    // after the model's: such a file passes as a block, so the load goes on to
    // the next option it refuses.
    let path = model().with_file_name("made-draft-named.gguf");
    let named = made_up().draft_bytes_named(Some((GgmlType::IQ2_S, GgmlType::Q2_0)), false);
    std::fs::write(&path, named).unwrap();
    let stderr = refuses(&["--drafters", path.to_str().unwrap(), "--window", "9"], "--window");
    assert!(stderr.contains("2 to 8"), "{stderr}");
    // A block made for a model of another depth is no block of this model.
    let mut deeper = made_up();
    deeper.shape.n_layer += 4;
    let path = model().with_file_name("deeper-draft-named.gguf");
    std::fs::write(&path, deeper.draft_bytes_named(None, false)).unwrap();
    let stderr = refuses(&["--drafters", path.to_str().unwrap()], "--drafters");
    assert!(stderr.contains("layer"), "it says which layer the block is: {stderr}");
}

#[test]
fn the_window_of_a_drafting_model_fits_the_step_that_verifies() {
    let block = mtp_file().to_str().unwrap();
    // A window is the newest token and at least one draft, and a step that
    // verifies drafts has the eight rows of the decode kernels.
    let stderr = refuses(&["--drafters", block, "--window", "9"], "--window");
    assert!(stderr.contains("2 to 8"), "{stderr}");
}

#[test]
fn a_draft_vocabulary_of_the_block_is_read_before_a_device_is_touched() {
    // The draft vocabulary is the head view of every drafter of the model,
    // the MTP block's too: a list that cannot be read is refused by name.
    let block = mtp_file().to_str().unwrap();
    let stderr =
        refuses(&["--drafters", block, "--draft-vocab", "/nowhere/v.txt"], "--draft-vocab");
    assert!(stderr.contains("/nowhere/v.txt"), "{stderr}");
    let list = model().with_file_name("made-vocabulary.txt");
    std::fs::write(&list, "# tokens\n5\n7\nseven\n").unwrap();
    let stderr = refuses(&["--drafters", block, "--draft-vocab", list.to_str().unwrap()], "line 4");
    assert!(stderr.contains("'seven' is not a token id"), "{stderr}");
}

/// `--ngram-table` (#185) for a model that has no n-gram block is refused by name before a device
/// is touched: the table would be read by no one. A table by type is for a model by name.
#[test]
fn an_ngram_table_for_a_model_without_one_is_refused_by_name() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("qwen4exp-binary");
    std::fs::create_dir_all(&dir).unwrap();
    let table = dir.join("table.gguf_file");
    let (_, second) = Synthetic::small(3).bytes_split(None);
    std::fs::write(&table, second).unwrap();
    let stderr = refuses(&["--ngram-table", table.to_str().unwrap()], "--ngram-table");
    assert!(stderr.contains("has no n-gram table to replace"), "{stderr}");
    // A mistake of the options is a usage error, as for a quant of a model that is a file.
    let output = ares(&["--ngram-table", "q8_0"]);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("name the file of the table"), "{stderr}");
}
