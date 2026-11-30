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
            .chain([&model.mtp.file, &model.dflash.file])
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
        for source in [&model.source, &model.mtp.source, &model.dflash.source] {
            assert!(hex(source.revision, 40), "{}", source.revision);
            assert_eq!(source.repository.split('/').count(), 2, "{}", source.repository);
        }
        assert_eq!(model.source.repository.split('/').next(), Some("unsloth"), "the issue's rule");
        assert!(model.licence.link.starts_with("https://huggingface.co/"), "{}", model.name);
        assert_eq!(model.family.len(), 3);
        assert!(model.family.iter().all(|norm| hex(norm.sha256, 64)));
        assert_eq!(table::named(&model.name.to_uppercase()), Some(model));
    }
    assert_eq!(table::names(), "qwen3.8-27b, qwen3.8-flash-next");
    assert!(table::named("qwen3.8").is_none());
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
                _ => {
                    let config = ares_model::qwen4exp::Config::from_gguf(&gguf).expect(&at);
                    ares_model::qwen4exp::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!((config.n_layer, config.experts.count), (48, 512), "{at}");
                    assert_eq!(gguf.tensors().len(), 1224, "{at}");
                }
            }
        }
    }
}
