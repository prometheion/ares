//! The source table holds together, and the headers it makes are those of the files.

use std::collections::{HashMap, HashSet};

use ares_gguf::Gguf;
use ares_hub::table::{self, File, Named};

fn hex(text: &str, digits: usize) -> bool {
    text.len() == digits && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn every_file() -> Vec<(&'static Named, &'static File)> {
    let files = |model: &'static Named| {
        let quants = model.quants.iter().flat_map(|quant| quant.files);
        quants
            .chain([&model.mtp.file])
            .chain(model.dflash.as_ref().map(|dflash| &dflash.file))
            .map(move |file| (model, file))
            .collect::<Vec<_>>()
    };
    table::models().iter().flat_map(files).collect()
}

#[test]
fn every_entry_is_a_pinned_file() {
    let mut size_of: HashMap<&str, u64> = HashMap::new();
    let mut paths = HashSet::new();
    for (model, file) in every_file() {
        assert!(hex(file.sha256, 64), "{}: {}", file.path, file.sha256);
        assert!(file.bytes > 1 << 20, "{}", file.path);
        assert!(paths.insert((model.name, file.path)), "{} twice", file.path);
        let plain = |c: char| c.is_ascii_alphanumeric() || "-_./".contains(c);
        assert!(file.path.chars().all(plain) && file.path.ends_with(".gguf"), "{}", file.path);
        assert!(!file.path.contains("..") && !file.path.starts_with('/'), "{}", file.path);
        let known = size_of.insert(file.sha256, file.bytes);
        assert!(known.is_none_or(|known| known == file.bytes), "{}", file.path);
    }
    for model in table::models() {
        let dflash = model.dflash.as_ref().map(|dflash| &dflash.source);
        for source in [&model.source, &model.mtp.source].into_iter().chain(dflash) {
            assert!(hex(source.revision, 40), "{}", source.revision);
            assert_eq!(source.repository.split('/').count(), 2, "{}", source.repository);
        }
        assert_eq!(model.source.repository.split('/').next(), Some("unsloth"), "the issue's rule");
        assert!(model.licence.link.starts_with("https://huggingface.co/"), "{}", model.name);
        assert_eq!(model.family.len(), 3);
        assert!(model.family.iter().all(|norm| hex(norm.sha256, 64)));
        assert_eq!(table::named(&model.name.to_uppercase()), Some(model));
    }
    assert_eq!(table::names(), "qwen3.8-27b, qwen3.8-flash-next, qwen4-35b-a3b");
    assert!(table::named("qwen3.8").is_none());
    // Qwen4 35B-A3B's quants carry the older block, which is not turned on by default
    // (`the_35b_names_unsloths_new_block_and_knows_the_older_one`).
    let by_default = |name| table::named(name).unwrap().mtp_by_default;
    assert!(by_default("qwen3.8-27b") && by_default("qwen3.8-flash-next"));
    assert!(!by_default("qwen4-35b-a3b"));
}

/// Qwen4 35B-A3B's own MTP block is unsloth's of 2026-12-07, newer than its quants' revision, and
/// the block those quants carry is known as the older one. A load by name drafts with the block
/// of the file the table names, so the 35B by name does not draft by default while its quants are
/// of the older block's revision: the new block drafts by default only with the quants of its own.
#[test]
fn the_35b_names_unsloths_new_block_and_knows_the_older_one() {
    let model = table::named("qwen4-35b-a3b").unwrap();
    assert_eq!(model.mtp.source.repository, model.source.repository);
    assert_eq!(model.mtp.source.revision, "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c");
    assert_ne!(model.mtp.source.revision, model.source.revision);
    assert_eq!(model.mtp.file.path, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf");
    assert_eq!(model.mtp.file.bytes, 2_006_805_984);
    let new = "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6";
    assert_eq!(model.mtp.file.sha256, new);
    let [older] = model.older_mtp else { panic!("{:?}", model.older_mtp) };
    assert!(older.tensor.starts_with("blk.40.") && hex(older.sha256, 64), "{older:?}");
    assert!(!model.mtp_by_default, "its quants carry the older block");
    // The other models' blocks are the ones of their quants' revision.
    for other in table::models().iter().filter(|other| other.name != model.name) {
        assert_eq!(other.mtp.source, other.source, "{}", other.name);
        assert!(other.older_mtp.is_empty(), "{}", other.name);
    }
}

/// A block is the older one by a norm of it; another block, or a file with no block, is not.
#[test]
fn an_older_block_is_told_by_its_norm() {
    use ares_hub::table::{Licence, Norm, Single, Source};
    use sha2::{Digest, Sha256};
    let older: String =
        Sha256::digest(b"the old norm").iter().map(|b| format!("{b:02x}")).collect();
    let source = Source { repository: "someone/Model-GGUF", revision: "0" };
    let single = || Single { source, file: File { path: "x", bytes: 1, sha256: "" } };
    let mut model = Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen4exp",
        licence: Licence { name: "none", link: "nowhere" },
        source,
        quants: &[],
        mtp: single(),
        mtp_by_default: true,
        older_mtp: vec![Norm { tensor: "blk.40.nextn.enorm.weight", sha256: older.leak() }].leak(),
        dflash: None,
        family: &[],
        shape: "",
        types: "",
    };
    let with = |norm: &'static [u8]| {
        move |name: &str| (name == "blk.40.nextn.enorm.weight").then_some(norm)
    };
    assert!(model.carries_older_block(&with(b"the old norm")));
    assert!(!model.carries_older_block(&with(b"the new norm")));
    assert!(!model.carries_older_block(&|_| None), "no block at all");
    model.older_mtp = &[];
    assert!(!model.carries_older_block(&with(b"the old norm")), "a model with no older block");
}

#[test]
fn every_quant_is_whole() {
    for model in table::models() {
        let mut names = HashSet::new();
        let mut bytes = 0;
        for quant in model.quants {
            assert!(names.insert(quant.name.to_lowercase()), "{} twice", quant.name);
            assert!(quant.bytes() >= bytes, "{} is out of order", quant.name);
            bytes = quant.bytes();
            assert_eq!(model.quant(&quant.name.to_lowercase()), Some(quant));
            let n = quant.files.len();
            for (i, file) in quant.files.iter().enumerate() {
                let end = format!("-{}", quant.name);
                let stem = match n {
                    1 => file.path.strip_suffix(".gguf"),
                    _ => file.path.strip_suffix(&format!("-{:05}-of-{n:05}.gguf", i + 1)),
                };
                assert!(stem.is_some_and(|stem| stem.ends_with(&end)), "{}", file.path);
            }
        }
        assert!(model.quant("UD-Q9").is_none());
        assert!(model.quant_names().contains("UD-IQ1_S, UD-IQ1_M"), "{}", model.quant_names());
    }
    assert_eq!(table::models()[0].quants.len(), 26);
    assert_eq!(table::models()[1].quants.len(), 13);
    assert_eq!(table::models()[2].quants.len(), 23);
}

#[test]
fn the_header_of_every_quant_is_a_model_of_the_size_of_its_files() {
    for model in table::models() {
        for quant in model.quants {
            let (header, bytes) = model.header(quant, false);
            let gguf = Gguf::hollow(&header, bytes).unwrap();
            let at = format!("{} {}", model.name, quant.name);
            assert_eq!(gguf.architecture(), Some(model.architecture), "{at}");
            // What the files hold besides their tensors is the tokenizer and their headers.
            let more = quant.bytes().checked_sub(gguf.tensors().iter().map(|t| t.size).sum());
            assert!(more.is_some_and(|more| more < 64 << 20), "{at}: {more:?}");
            match model.name {
                "qwen3.8-27b" => {
                    let config = ares_model::qwen35::Config::from_gguf(&gguf).expect(&at);
                    let weights = ares_model::qwen35::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!((config.n_layer, config.n_embd), (64, 5120), "{at}");
                    // The smallest quants come without the block, and nothing else is missing.
                    let without = ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S"];
                    assert_eq!(weights.nextn.is_none(), without.contains(&quant.name), "{at}");
                    let n = if weights.nextn.is_some() { 866 } else { 851 };
                    assert_eq!(gguf.tensors().len(), n, "{at}");
                    // With the block a fetched drafter would bring, every quant has it.
                    let (header, bytes) = model.header(quant, true);
                    let gguf = Gguf::hollow(&header, bytes).unwrap();
                    let config = ares_model::qwen35::Config::from_gguf(&gguf).expect(&at);
                    let weights = ares_model::qwen35::Weights::load(&gguf, &config).expect(&at);
                    assert!(weights.nextn.is_some() && gguf.tensors().len() == 866, "{at}");
                }
                "qwen3.8-flash-next" => {
                    let config = ares_model::qwen4exp::Config::from_gguf(&gguf).expect(&at);
                    ares_model::qwen4exp::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!((config.n_layer, config.experts().count), (48, 512), "{at}");
                    assert_eq!(gguf.tensors().len(), 1224, "{at}");
                }
                _ => {
                    // Every quant carries the MTP block as layer 40, and the products that read
                    // one input merged: 912 tensors where the split layout would have 1063.
                    let config = ares_model::qwen4exp::Config::from_gguf(&gguf).expect(&at);
                    ares_model::qwen4exp::Weights::load(&gguf, &config).expect(&at);
                    ares_model::qwen4exp::MtpWeights::load(&gguf, &config).expect(&at);
                    let shape = (config.n_layer, config.n_nextn, config.experts().count);
                    assert_eq!(shape, (40, 1, 256), "{at}");
                    assert_eq!((config.n_embd, config.n_ctx), (2048, 1 << 20), "{at}");
                    assert_eq!(gguf.tensors().len(), 912, "{at}");
                }
            }
        }
    }
}

#[test]
fn a_file_is_of_a_model_by_the_bytes_of_its_norms() {
    use ares_hub::table::{Licence, Norm, Single, Source};
    use sha2::{Digest, Sha256};

    let sha = |data: &[u8]| -> &'static str {
        Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect::<String>().leak()
    };
    let source = Source { repository: "someone/Model-GGUF", revision: "0" };
    let single = || Single { source, file: File { path: "x", bytes: 1, sha256: "" } };
    let mut model = Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen35",
        licence: Licence { name: "none", link: "nowhere" },
        source,
        quants: &[],
        mtp: single(),
        mtp_by_default: true,
        older_mtp: &[],
        dflash: Some(single()),
        family: vec![
            Norm { tensor: "output_norm.weight", sha256: sha(b"the last norm") },
            Norm { tensor: "blk.0.attn_norm.weight", sha256: sha(b"the first norm") },
        ]
        .leak(),
        shape: "",
        types: "",
    };
    type Tensors = &'static [(&'static str, &'static [u8])];
    let is = |model: &Named, architecture: &str, tensors: Tensors| {
        let data = |name: &str| tensors.iter().find(|(is, _)| *is == name).map(|(_, data)| *data);
        model.is_of(architecture, &data)
    };
    let last: (&str, &[u8]) = ("output_norm.weight", b"the last norm");
    let whole: Tensors = vec![last, ("blk.0.attn_norm.weight", b"the first norm")].leak();
    let trained: Tensors = vec![last, ("blk.0.attn_norm.weight", b"another norm")].leak();
    assert!(is(&model, "qwen35", whole), "in every quant, and in a finetune that left them");
    assert!(!is(&model, "qwen4exp", whole), "of another architecture");
    assert!(!is(&model, "qwen35", trained), "a finetune that trained them");
    assert!(!is(&model, "qwen35", vec![last].leak()), "one of them is not there");
    assert_eq!(table::family("qwen35", &|_| Some(b"a norm".as_slice())), None);
    // A model the table has no norms of is no file's.
    model.family = &[];
    assert!(!is(&model, "qwen35", whole));
}

/// On real files, none of which is needed.
#[test]
fn the_real_files_are_of_their_models() {
    for (variable, name) in [
        ("ARES_TEST_QWEN38_27B", Some("qwen3.8-27b")),
        ("ARES_TEST_QWEN38_27B_IQ2", Some("qwen3.8-27b")),
        ("ARES_TEST_FLASH_NEXT", Some("qwen3.8-flash-next")),
        ("ARES_TEST_QWEN4_35B", Some("qwen4-35b-a3b")),
        ("ARES_TEST_QWEN35_0_8B", None),
    ] {
        let Some(path) = std::env::var_os(variable) else {
            eprintln!("skipped: set {variable} to run this test on that file");
            continue;
        };
        let gguf = Gguf::open(path).unwrap();
        let data = |name: &str| gguf.tensor(name).map(|tensor| gguf.data(tensor));
        let found = table::family(gguf.architecture().unwrap(), &data);
        assert_eq!(found.map(|model| model.name), name, "{variable}");
    }
}
