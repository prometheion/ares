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
            .chain(model.mtp.iter().map(|mtp| &mtp.file))
            .chain(model.dflash.as_ref().map(|dflash| &dflash.file))
            .chain(model.mmproj.as_ref().map(|mmproj| &mmproj.file))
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
        let mp = model.mmproj.as_ref().map(|mmproj| &mmproj.source);
        let mtp = model.mtp.as_ref().map(|mtp| &mtp.source);
        for source in [&model.source].into_iter().chain(mtp).chain(dflash).chain(mp) {
            assert!(hex(source.revision, 40), "{}", source.revision);
            assert_eq!(source.repository.split('/').count(), 2, "{}", source.repository);
        }
        assert_eq!(model.source.repository.split('/').next(), Some("unsloth"), "the issue's rule");
        assert!(model.licence.link.starts_with("https://huggingface.co/"), "{}", model.name);
        // Muse Glimmer's UD-Q4_K_XL and its NVFP4 file are each made of other weights than its other
        // quants.
        let sets = if model.name == "muse-glimmer" { 3 } else { 1 };
        assert_eq!(model.family.len(), sets, "{}", model.name);
        for set in model.family {
            assert_eq!(set.len(), 3);
            assert!(set.iter().all(|norm| hex(norm.sha256, 64)));
        }
        assert_eq!(table::named(&model.name.to_uppercase()), Some(model));
    }
    assert_eq!(
        table::names(),
        "qwen3.8-27b, qwen3.8-flash-next, qwen4-35b-a3b, muse-glimmer, mistral-5-nano"
    );
    assert!(table::named("qwen3.8").is_none());
    // Models with an MTP block draft by default where the table says so; Qwen4 35B-A3B's quants
    // of an older revision do not (`the_35b_names_unsloths_new_block_and_takes_the_older_quants`).
    for model in table::models() {
        assert!(!model.mtp_by_default || model.mtp.is_some(), "{}", model.name);
        assert!(model.drafts_by_default(), "{}", model.name);
    }
    // RadixArk states no licence for its drafter of the 35B.
    assert!(table::named("qwen4-35b-a3b").unwrap().dflash.is_none());
    let muse = table::named("muse-glimmer").unwrap();
    assert!(muse.mtp.is_none());
    assert_eq!(muse.architecture, "muse-glimmer");
    assert_eq!(
        muse.dflash.as_ref().map(|d| d.file.path),
        Some("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    );
}

/// Mistral 5 Nano's official image projector is unsloth's BF16 file in the model's repository: the
/// tile kernels take BF16, and ggml-org's Q8_0 is smaller but not the makers' file.
#[test]
fn mistral_5_nano_names_its_bf16_projector() {
    let model = table::named("mistral-5-nano").unwrap();
    let mmproj = model.mmproj.as_ref().expect("Mistral 5 Nano has an image projector");
    assert_eq!(mmproj.source, model.source);
    assert_eq!(mmproj.file.path, "mmproj-BF16.gguf");
    assert_eq!(mmproj.file.bytes, 3_375_479_264);
    assert_eq!(
        mmproj.file.sha256,
        "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b"
    );
    assert!(mmproj.file.older.is_empty());
    for other in table::models().iter().filter(|other| other.name != model.name) {
        assert!(other.mmproj.is_none(), "{}", other.name);
    }
}

/// Qwen4 35B-A3B's quants and MTP block are unsloth's of 2026-12-07, and the quants of the revision
/// before it are taken too, a file of the same path and size by its sha256 there: a download made
/// before stays good. The block those carry is known as the older one, by which a load by name
/// drafts with none by default (`ares-server`'s drafters); the new block drafts by default.
#[test]
fn the_35b_names_unsloths_new_block_and_takes_the_older_quants() {
    let model = table::named("qwen4-35b-a3b").unwrap();
    let mtp = model.mtp.as_ref().expect("the model carries an MTP block");
    assert_eq!(model.source.revision, "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c");
    assert_eq!(mtp.source, model.source);
    assert_eq!(mtp.file.path, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf");
    assert_eq!(mtp.file.bytes, 2_006_805_984);
    let new = "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6";
    assert_eq!(mtp.file.sha256, new);
    assert!(mtp.file.older.is_empty(), "the older block alone is not taken");
    let [older] = model.older_mtp else { panic!("{:?}", model.older_mtp) };
    assert!(older.tensor.starts_with("blk.40.") && hex(older.sha256, 64), "{older:?}");
    assert!(model.mtp_by_default);
    // One file of every quant holds the block and changed; the others are as they were.
    for quant in model.quants {
        let changed: Vec<_> = quant.files.iter().filter(|file| !file.older.is_empty()).collect();
        let [file] = changed[..] else { panic!("{}: {changed:?}", quant.name) };
        let [before] = file.older else { panic!("{}: {:?}", quant.name, file.older) };
        assert!(hex(before, 64) && *before != file.sha256, "{}", quant.name);
        assert!(file.is(before) && file.is(file.sha256) && !file.is(new));
    }
    let q4 = model.quant("UD-Q4_K_XL").unwrap();
    let before = "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8";
    assert!(q4.files.iter().any(|file| file.older == [before]), "{q4:?}");
    // The other models take no older files, and their blocks are of their quants' revision.
    for other in table::models().iter().filter(|other| other.name != model.name) {
        if let Some(mtp) = &other.mtp {
            assert_eq!(mtp.source, other.source, "{}", other.name);
        }
        assert!(other.older_mtp.is_empty(), "{}", other.name);
        let files = other.quants.iter().flat_map(|quant| quant.files);
        assert!(
            files.chain(other.mtp.iter().map(|mtp| &mtp.file)).all(|file| file.older.is_empty()),
            "{}",
            other.name
        );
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
    let single = || Single { source, file: File { path: "x", bytes: 1, sha256: "", older: &[] } };
    let mut model = Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen4exp",
        licence: Licence { name: "none", link: "nowhere" },
        source,
        quants: &[],
        mtp: Some(single()),
        mtp_by_default: true,
        older_mtp: vec![Norm { tensor: "blk.40.nextn.enorm.weight", sha256: older.leak() }].leak(),
        dflash: None,
        mmproj: None,
        tables: &[],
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
        let first = match model.name {
            "muse-glimmer" => "UD-IQ2_XXS, UD-IQ2_XS",
            "mistral-5-nano" => "UD-IQ2_XXS, UD-Q2_K_XL",
            _ => "UD-IQ1_S, UD-IQ1_M",
        };
        assert!(model.quant_names().contains(first), "{}", model.quant_names());
    }
    assert_eq!(table::models()[0].quants.len(), 26);
    assert_eq!(table::models()[1].quants.len(), 13);
    assert_eq!(table::models()[2].quants.len(), 23);
    assert_eq!(table::models()[3].quants.len(), 16);
    assert_eq!(table::models()[4].quants.len(), 6);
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
                "qwen4-35b-a3b" => {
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
                "mistral-5-nano" => {
                    let config = ares_model::nemochonk::Config::from_gguf(&gguf).expect(&at);
                    ares_model::nemochonk::Weights::load(&gguf, &config).expect(&at);
                    assert!(config.block.is_none(), "{at}: no quant holds the MTP block");
                    let shape = (config.n_layer(), config.n_embd, config.n_vocab, config.n_ctx);
                    assert_eq!(shape, (40, 3072, 262_144, 1 << 20), "{at}");
                    assert_eq!(gguf.tensors().len(), 1048, "{at}");
                }
                _ => {
                    let config = ares_model::muse_glimmer::Config::from_gguf(&gguf).expect(&at);
                    ares_model::muse_glimmer::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!(
                        (config.n_layer, config.n_embd, config.n_ff),
                        (52, 6656, 19968),
                        "{at}"
                    );
                    assert_eq!((config.n_vocab, config.n_ctx), (202048, 1 << 20), "{at}");
                    assert_eq!(gguf.tensors().len(), 731, "{at}");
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
    let set = |last: &[u8], first: &[u8]| -> &'static [Norm] {
        vec![
            Norm { tensor: "output_norm.weight", sha256: sha(last) },
            Norm { tensor: "blk.0.attn_norm.weight", sha256: sha(first) },
        ]
        .leak()
    };
    let source = Source { repository: "someone/Model-GGUF", revision: "0" };
    let single = || Single { source, file: File { path: "x", bytes: 1, sha256: "", older: &[] } };
    let mut model = Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen35",
        licence: Licence { name: "none", link: "nowhere" },
        source,
        quants: &[],
        mtp: Some(single()),
        mtp_by_default: true,
        older_mtp: &[],
        dflash: Some(single()),
        mmproj: None,
        tables: &[],
        family: vec![
            set(b"the last norm", b"the first norm"),
            set(b"the last norm retrained", b"the first norm retrained"),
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
    // Quants made of another version of the weights have norms of their own, all of one set.
    let retrained: (&str, &[u8]) = ("blk.0.attn_norm.weight", b"the first norm retrained");
    let other: Tensors =
        vec![("output_norm.weight", b"the last norm retrained" as &[u8]), retrained].leak();
    assert!(is(&model, "qwen35", other), "the second set");
    assert!(!is(&model, "qwen35", vec![last, retrained].leak()), "one norm of each set");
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
        ("ARES_TEST_MUSE", Some("muse-glimmer")),
        ("ARES_TEST_MISTRAL5_NANO", Some("mistral-5-nano")),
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

/// Qwen4 35B-A3B's n-gram table comes in four types as files of their own, every quant keeps its
/// own as its last file, and a load that names another table takes the quant without that file.
#[test]
fn the_35b_has_its_table_in_four_types_and_every_quant_keeps_its_own_apart() {
    use ares_core::GgmlType::{BF16, IQ4_NL, Q5_1, Q8_0};
    use ares_hub::TableChoice;
    let model = table::named("qwen4-35b-a3b").unwrap();
    let types: Vec<_> = model.tables.iter().map(|table| table.ty).collect();
    assert_eq!(types, [BF16, Q8_0, Q5_1, IQ4_NL]);
    assert_eq!(model.table_types(), "bf16, q8_0, q5_1, iq4_nl");
    for table in model.tables {
        let file = &table.file;
        assert!(hex(file.sha256, 64) && file.bytes > 1 << 30, "{}", file.path);
        assert!(file.path.starts_with("engram/") && file.path.ends_with(".gguf_file"));
        assert_eq!(model.table(table.ty), Some(table));
    }
    for quant in model.quants {
        let at = format!("{} {}", model.name, quant.name);
        assert!(quant.table, "{at}");
        let own = quant.own_table().expect(&at);
        assert_eq!(own, quant.files.last().unwrap(), "{at}");
        assert_eq!(quant.body().len() + 1, quant.files.len(), "{at}");
        // The quant's own table is the file of its type up to the three header integers.
        let ty = model
            .tensors(quant, false)
            .iter()
            .find(|tensor| tensor.name == "per_layer_token_embd.weight")
            .expect(&at)
            .ty;
        let listed = model.table(ty).expect(&at);
        assert_eq!(listed.file.bytes, own.bytes, "{at}");
        // Every choice of a table: the files and the bytes agree.
        for choice in [TableChoice::Own, TableChoice::Elsewhere, TableChoice::Listed(listed)] {
            let files = quant.files_with(choice);
            assert_eq!(
                files.iter().map(|f| f.bytes).sum::<u64>(),
                quant.bytes_with(choice),
                "{at}"
            );
        }
        assert_eq!(quant.bytes_with(TableChoice::Own), quant.bytes());
        assert_eq!(quant.bytes_with(TableChoice::Elsewhere) + own.bytes, quant.bytes(), "{at}");
        // Another table: its type in the header a plan is made of.
        let (header, bytes) = model.header_with(quant, false, Some(BF16));
        let gguf = Gguf::hollow(&header, bytes).unwrap();
        let tensor = gguf.tensor("per_layer_token_embd.weight").expect(&at);
        assert_eq!(tensor.ty, BF16, "{at}");
    }
    for other in table::models().iter().filter(|model| model.name != "qwen4-35b-a3b") {
        assert!(other.tables.is_empty());
        assert!(other.quants.iter().all(|quant| !quant.table && quant.own_table().is_none()));
    }
}
