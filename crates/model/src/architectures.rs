//! The architectures a pipeline runs: one table, whose rows are plain functions from a file to
//! what the pipelines read of it ([`Shape`], [`Tensors`]; `docs/dev/architecture/pipelines.md`,
//! "What an architecture provides"). A row has no code in a step: its functions are called at
//! load. Whoever asks what a file is asks here: the server's load and its check, `--help-json`,
//! the drafters ([`crate::drafters`]), the adapters ([`crate::lora`]) and the self-check.

use ares_gguf::{Gguf, GgufBuilder};

use crate::pipeline::{DraftBlock, Shape, Tensors};
use crate::qwen4exp::MtpWeights;
use crate::{muse_glimmer, nemochonk, qwen4exp, qwen35};

/// Why an architecture refused a file: its own error, in its own words.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct Error(Box<dyn std::error::Error + Send + Sync>);

impl Error {
    /// The refusal `error` of an architecture.
    pub fn of(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self(Box::new(error))
    }
}

/// An architecture a pipeline runs.
#[derive(Debug)]
pub struct Architecture {
    /// `general.architecture` of its files.
    pub name: &'static str,
    /// Its MTP block in a file of the block alone, where it has one that a pipeline runs.
    pub block: Option<Block>,
    /// The shape of a model of it. The keys are read strictly: one that is unknown or missing is
    /// refused by its name.
    pub shape: fn(&Gguf) -> Result<Shape, Error>,
    /// The tensors by role, checked against the shape. The MTP block is among those of a dense
    /// model whose file carries it; a mixture's is read when it is to draft
    /// ([`Architecture::block_of`]), and a file whose block is not the model's serves without it.
    pub tensors: for<'g> fn(&'g Gguf) -> Result<Tensors<'g>, Error>,
}

/// The MTP block of an architecture, as a file of its own holds it.
#[derive(Debug)]
pub struct Block {
    /// The architecture its files name, beside the model's own; the model's where they have none.
    pub name: &'static str,
    /// What its files are, as a clause for the refusal of another file.
    pub described: &'static str,
    /// Whether a file holds the block alone.
    pub is_file: fn(&Gguf) -> bool,
    /// What of a file, the model's or one of the block alone, is the block; `None` where it holds
    /// none.
    pub form: fn(&Gguf) -> Option<BlockForm>,
    /// The block of a file of its own (the first) for the model of a file (the second), refused by
    /// what it is where it is none of this model.
    pub tensors: for<'g> fn(&'g Gguf, &Gguf) -> Result<DraftBlock<'g>, Error>,
}

/// The MTP block among the tensors of a file.
pub struct BlockForm {
    /// The metadata of a file of the block alone.
    pub meta: GgufBuilder,
    /// Whether most of its weights are experts.
    pub experts: bool,
    /// Whether the tensor of a name is the block's.
    pub holds: Box<dyn Fn(&str) -> bool>,
}

impl std::fmt::Debug for BlockForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockForm").field("experts", &self.experts).finish_non_exhaustive()
    }
}

/// The table, in the stable order `ares --help-json` lists it.
pub static ARCHITECTURES: &[Architecture] = &[
    // Qwen3.5 and Qwen3.8 dense.
    Architecture {
        name: qwen35::config::ARCHITECTURE,
        block: Some(Block {
            name: qwen35::MTP_ARCHITECTURE,
            described: "an MTP block is a file of architecture 'qwen35-mtp', or of 'qwen35' that \
                        holds the block alone",
            is_file: qwen35::is_mtp_file,
            form: qwen35::weights::block_form,
            tensors: |file, model| {
                let config = qwen35::Config::from_gguf(model).map_err(Error::of)?;
                let block = qwen35::weights::mtp_of_file(file, &config).map_err(Error::of)?;
                Ok(DraftBlock::Layer(Box::new(block.into())))
            },
        }),
        shape: |gguf| Ok(qwen35::Config::from_gguf(gguf).map_err(Error::of)?.shape()),
        tensors: |gguf| {
            let config = qwen35::Config::from_gguf(gguf).map_err(Error::of)?;
            Ok(qwen35::Weights::load(gguf, &config).map_err(Error::of)?.into())
        },
    },
    // Qwen3.8 Flash-Next, Qwen4 35B-A3B and the dense Qwen4.
    Architecture {
        name: qwen4exp::config::ARCHITECTURE,
        block: Some(Block {
            name: qwen4exp::weights::MTP_ARCHITECTURE,
            described: "an MTP block is a file of architecture 'qwen4exp-mtp', or of 'qwen4exp' \
                        that holds the block alone (nextn_predict_layers 1, its tensors blk.<n>.*)",
            is_file: MtpWeights::is_block_file,
            form: qwen4exp::weights::block_form,
            tensors: |file, model| {
                let config = qwen4exp::Config::from_gguf(model).map_err(Error::of)?;
                streams_block(file, &config)
            },
        }),
        shape: |gguf| Ok(qwen4exp::Config::from_gguf(gguf).map_err(Error::of)?.shape()),
        tensors: |gguf| {
            let config = qwen4exp::Config::from_gguf(gguf).map_err(Error::of)?;
            let weights = qwen4exp::Weights::load(gguf, &config).map_err(Error::of)?;
            let mut tensors = Tensors::from(weights);
            // A dense file that carries its block as the layer after its own drafts with it.
            if config.n_nextn == 1 && config.is_dense() {
                tensors.mtp = Some(streams_block(gguf, &config)?);
            }
            Ok(tensors)
        },
    },
    // Muse Glimmer 1.5 30B.
    Architecture {
        name: muse_glimmer::config::ARCHITECTURE,
        block: None,
        shape: |gguf| Ok(muse_glimmer::Config::from_gguf(gguf).map_err(Error::of)?.shape()),
        tensors: |gguf| {
            let config = muse_glimmer::Config::from_gguf(gguf).map_err(Error::of)?;
            Ok(muse_glimmer::Weights::load(gguf, &config).map_err(Error::of)?.into())
        },
    },
    // Mistral 5 Nano.
    Architecture {
        name: nemochonk::config::ARCHITECTURE,
        block: Some(Block {
            name: nemochonk::config::ARCHITECTURE,
            described: "an MTP block is a file of architecture 'nemochonk' that holds the block \
                        alone (nextn_predict_layers 1, its tensors blk.<n>.*)",
            is_file: nemochonk::MtpWeights::is_block_file,
            form: nemochonk::weights::block_form,
            tensors: |file, model| {
                let config = nemochonk::Config::from_gguf(model).map_err(Error::of)?;
                let block = nemochonk::MtpWeights::load(file, &config).map_err(Error::of)?;
                Ok(DraftBlock::Streams(Box::new(block.into())))
            },
        }),
        shape: |gguf| Ok(nemochonk::Config::from_gguf(gguf).map_err(Error::of)?.shape()),
        tensors: |gguf| {
            let config = nemochonk::Config::from_gguf(gguf).map_err(Error::of)?;
            Ok(nemochonk::Weights::load(gguf, &config).map_err(Error::of)?.into())
        },
    },
];

/// The MTP block that `file` holds, for a Qwen4 of configuration `config`.
fn streams_block<'g>(file: &'g Gguf, config: &qwen4exp::Config) -> Result<DraftBlock<'g>, Error> {
    let block = MtpWeights::load(file, config).map_err(Error::of)?;
    Ok(DraftBlock::Streams(Box::new(block.into())))
}

/// The architecture of `name`, where a pipeline runs it.
pub fn named(name: &str) -> Option<&'static Architecture> {
    ARCHITECTURES.iter().find(|architecture| architecture.name == name)
}

/// The architecture of the model in `gguf`, where a pipeline runs it. A file of a block under the
/// block's own architecture is no model.
pub fn of(gguf: &Gguf) -> Option<&'static Architecture> {
    named(gguf.architecture()?)
}

/// [`of`], or the refusal of a file no pipeline runs.
pub fn read(gguf: &Gguf) -> Result<&'static Architecture, Error> {
    let name = gguf.architecture().unwrap_or("none");
    named(name).ok_or_else(|| Error(format!("no pipeline runs the architecture '{name}'").into()))
}

/// The architecture whose MTP block `gguf` may hold: that of a model file, or that of a file of
/// the block alone.
pub fn of_block(gguf: &Gguf) -> Option<(&'static Architecture, &'static Block)> {
    let name = gguf.architecture()?;
    ARCHITECTURES.iter().find_map(|architecture| {
        let block = architecture.block.as_ref()?;
        (architecture.name == name || block.name == name).then_some((architecture, block))
    })
}

/// Whether the model file `gguf` carries its MTP block among its tensors.
pub fn carries_block(gguf: &Gguf) -> bool {
    let Some((_, block)) = of_block(gguf).filter(|(_, block)| !(block.is_file)(gguf)) else {
        return false;
    };
    let form = (block.form)(gguf);
    form.is_some_and(|form| gguf.tensors().iter().any(|tensor| (form.holds)(&tensor.name)))
}

/// The bytes of the MTP block that `gguf` holds, a file of the block or a model file that carries
/// it, but its routed experts': what lies on the device for good, while the experts are in the
/// tiers of the expert store. The experts are those llama.cpp's names say (`*_exps`).
pub fn block_bytes_but_experts(gguf: &Gguf) -> u64 {
    let form = of_block(gguf).and_then(|(_, block)| (block.form)(gguf));
    let held = |name: &str| form.as_ref().is_none_or(|form| (form.holds)(name));
    let tensors = gguf.tensors().iter().filter(|tensor| held(&tensor.name));
    tensors.filter(|tensor| !tensor.name.contains("_exps")).map(|tensor| tensor.size).sum()
}

impl Architecture {
    /// What a file of its MTP block is, or that it has none: a clause for the refusal of a file
    /// that is no drafter of its model.
    pub fn described_block(&self) -> String {
        match &self.block {
            Some(block) => block.described.to_owned(),
            None => format!("a {} model has no MTP block", self.name),
        }
    }

    /// The MTP block of `file`, a file of the block alone, for the model of `model`.
    pub fn block_of<'g>(&self, file: &'g Gguf, model: &Gguf) -> Result<DraftBlock<'g>, Error> {
        match &self.block {
            Some(block) => (block.tensors)(file, model),
            None => Err(Error(self.described_block().into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_architecture_is_named_once_and_no_block_is_a_model() {
        let mut names: Vec<&str> = ARCHITECTURES.iter().map(|a| a.name).collect();
        assert_eq!(names, ["qwen35", "qwen4exp", "muse-glimmer", "nemochonk"]);
        let blocks = ARCHITECTURES.iter().filter_map(|a| Some((a.name, a.block.as_ref()?.name)));
        names.extend(blocks.filter(|(model, block)| model != block).map(|(_, block)| block));
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "a name stands once in the table");
        assert!(named("qwen35-mtp").is_none() && named("dflash").is_none());
    }

    /// The code the pipelines share names no architecture: what a model is, they read from its
    /// description. Comments may, and the tests, which need a model.
    #[test]
    fn no_shared_code_names_an_architecture() {
        let names: Vec<String> = ARCHITECTURES
            .iter()
            .flat_map(|a| [Some(a.name), a.block.as_ref().map(|block| block.name)])
            .flatten()
            .flat_map(|name| [name.to_owned(), name.replace('-', "_")])
            .collect();
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut folders =
            ["blocks", "dense", "mixture", "pipeline"].map(|f| source.join(f)).to_vec();
        let (mut files, mut found) = (0, Vec::new());
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                    continue;
                }
                files += 1;
                let text = std::fs::read_to_string(&path).unwrap();
                // A file of tests alone, and the modules of tests in the others: from their
                // attribute to the brace that closes them.
                let of_tests = ["tests.rs", "pinned.rs"].map(|name| path.ends_with(name));
                let mut in_tests = of_tests.contains(&true);
                let mut lines = text.lines().enumerate().peekable();
                while let Some((at, line)) = lines.next() {
                    let next = lines.peek().map_or("", |(_, next)| next);
                    in_tests |= line == "#[cfg(test)]" && next.ends_with('{');
                    let code = line.split("//").next().unwrap_or_default();
                    if !in_tests && names.iter().any(|name| code.contains(name.as_str())) {
                        found.push(format!("{}:{}: {line}", path.display(), at + 1));
                    }
                    in_tests &= line != "}" || of_tests.contains(&true);
                }
            }
        }
        assert!(files > 50, "{files} files under {}", source.display());
        assert!(found.is_empty(), "shared code names an architecture:\n{}", found.join("\n"));
    }

    #[test]
    fn an_architecture_without_a_block_says_so() {
        let muse = named("muse-glimmer").unwrap();
        assert_eq!(muse.described_block(), "a muse-glimmer model has no MTP block");
        assert!(named("qwen35").unwrap().described_block().contains("'qwen35-mtp'"));
    }
}
