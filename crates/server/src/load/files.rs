//! What a load reads besides the model file, before a device is touched: the
//! drafters' files, the draft vocabulary, the image projector and the chat
//! template. A file that is not what its option says is refused by what it is.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ares_core::units::Bytes;
use ares_gguf::Gguf;
use ares_model::architectures::Architecture;
use ares_model::vision::{self, Projector};
use ares_tokenizer::ChatOptions;

use super::{LoadError, refuse};
use crate::plan::{Backend, Drafter, LoadOptions, ProjectorWeights};

/// Whether the model's MTP block takes part in speculation: when
/// `--drafters` names `mtp`, or names nothing and the model has one
/// (`has_block`). `--drafters mtp` for a model with none is refused, saying
/// `no_block`.
pub(crate) fn mtp_takes_part(
    options: &LoadOptions,
    has_block: bool,
    no_block: &str,
) -> Result<bool, LoadError> {
    let Some(list) = &options.drafters else {
        return Ok(has_block);
    };
    let asked = list.contains(&Drafter::Mtp);
    if asked && !has_block {
        return Err(refuse(format!("--drafters mtp: {no_block}")));
    }
    Ok(asked)
}

/// The drafters from files of their own that `--drafters` names, each
/// recognised by its file: an MTP block of the model (the block of a model
/// whose file carries none or another one; its [`Architecture`] says which files
/// hold one) and a DFlash drafter (architecture `dflash`), one of each at
/// most. A file that is no drafter of this model is refused by what it is.
pub(crate) struct DrafterFiles {
    pub mtp: Option<(PathBuf, Gguf)>,
    pub dflash: Option<Arc<ares_model::dflash::File>>,
}

pub(crate) fn drafter_files(
    options: &LoadOptions,
    architecture: &Architecture,
) -> Result<DrafterFiles, LoadError> {
    let mut files = DrafterFiles { mtp: None, dflash: None };
    // A kind that is not in the model file is a file by now (`super::drafters`).
    if options.drafters.iter().flatten().any(|drafter| *drafter == Drafter::Dflash) {
        return Err(refuse(
            "--drafters dflash: the drafter is not there, and only the server fetches it; a file \
             of it is named by its path",
        ));
    }
    for drafter in options.drafters.iter().flatten() {
        let Drafter::File(path) = drafter else { continue };
        let named = |e: String| refuse(format!("--drafters {}: {e}", path.display()));
        let gguf = Gguf::open(path).map_err(|e| named(e.to_string()))?;
        let dflash = gguf.architecture() == Some(ares_model::dflash::ARCHITECTURE);
        let block = architecture.block.as_ref().is_some_and(|block| (block.is_file)(&gguf));
        if dflash && files.dflash.is_none() {
            let file = ares_model::dflash::File::open(path).map_err(|e| named(e.to_string()))?;
            files.dflash = Some(Arc::new(file));
        } else if block && files.mtp.is_none() {
            files.mtp = Some((path.clone(), gguf));
        } else if dflash || block {
            return Err(refuse("--drafters: one MTP block and one DFlash drafter at most"));
        } else {
            return Err(named(format!(
                "a file of architecture '{}' is no drafter of this model ({}; a DFlash drafter is a \
                 file of architecture 'dflash')",
                gguf.architecture().unwrap_or("none"),
                architecture.described_block()
            )));
        }
    }
    if files.mtp.is_some() && options.drafters.iter().flatten().any(|d| *d == Drafter::Mtp) {
        return Err(refuse(
            "--drafters: mtp names the MTP block of the model file and a file names another; \
             the model drafts with one",
        ));
    }
    Ok(files)
}

/// The token ids of the draft vocabulary file `--draft-vocab` names for the
/// model `model` ([`ares_model::files::read_draft_vocabulary_for`]: a list made
/// for another tokenizer is refused); an empty list is refused.
pub(crate) fn read_vocabulary(path: &Path, model: &Gguf) -> Result<Arc<[u32]>, LoadError> {
    let tokens = ares_model::files::read_draft_vocabulary_for(path, model)
        .map_err(|e| refuse(format!("--draft-vocab {}: {e}", path.display())))?;
    if tokens.is_empty() {
        return Err(refuse(format!("--draft-vocab {}: the list is empty", path.display())));
    }
    Ok(tokens.into())
}

/// Opens the projector of `--mmproj` for a model of width `n_embd`, with the
/// limits and the home of the options; read and checked before a device is
/// touched.
pub(crate) fn open_projector(
    options: &LoadOptions,
    n_embd: usize,
) -> Result<Option<Projector>, LoadError> {
    let Some(path) = &options.mmproj else {
        if options.mmproj_weights != ProjectorWeights::Ram || options.image_max_tokens.is_some() {
            return Err(refuse(
                "--mmproj-weights and --image-max-tokens are for a projector, and --mmproj names \
                 none",
            ));
        }
        return Ok(None);
    };
    let failed = |what: String| refuse(format!("--mmproj {}: {what}", path.display()));
    let gguf = Gguf::open(path).map_err(|e| failed(e.to_string()))?;
    if gguf.architecture() != Some("clip") {
        return Err(failed(format!(
            "the file is not a projector (its architecture is {})",
            gguf.architecture().unwrap_or("not declared")
        )));
    }
    let home = match options.mmproj_weights {
        ProjectorWeights::Ram => vision::Home::Ram,
        ProjectorWeights::Vram => vision::Home::Vram,
    };
    // The layout of the weights and of the scratch follows the backend's tile kernels (the step
    // of their inputs, the form of their activations), so it is planned for the backend the
    // load will run on.
    let (backend, _) = super::devices::backend_of(options)?;
    let layout = match backend {
        Backend::Cuda | Backend::Hip => vision::Layout::of::<ares_gpu::Cuda>(),
        Backend::Vulkan => vision::Layout::of::<ares_gpu::Vulkan>(),
    };
    let max_rows = options.image_max_tokens.map(|rows| rows as usize);
    let projector =
        Projector::open(gguf, max_rows, home, layout).map_err(|e| failed(e.to_string()))?;
    let (min_rows, max_rows) = projector.rows();
    if projector.n_out() as usize != n_embd {
        return Err(failed(format!(
            "its rows have {} values and the model's {n_embd}: it is another model's projector",
            projector.n_out()
        )));
    }
    tracing::info!(
        path = %path.display(),
        "images: the projector's tower on {} ({}, {} blocks), images of {} to {} rows, its \
         weights in {} ({} of VRAM and {} of page-locked RAM)",
        projector.backend(),
        projector.kind().name(),
        projector.n_layer(),
        min_rows,
        max_rows,
        match home {
            vision::Home::Ram => "RAM, uploaded block by block for every new image",
            vision::Home::Vram => "VRAM",
        },
        Bytes(projector.vram_bytes()),
        Bytes(projector.pinned_bytes()),
    );
    Ok(Some(projector))
}

/// The settings a model renders conversations with: the variables of the
/// chat template, and the template of `--chat-template-file` in place of the
/// file's, compiled with the model's tokenizer. Also the text of the template
/// that is in effect, if there is one.
pub(crate) fn chat_options(
    options: &LoadOptions,
    tokenizer: &ares_tokenizer::Tokenizer,
) -> Result<(ChatOptions, Option<String>), LoadError> {
    let mut chat =
        ChatOptions { variables: options.chat_variables.clone(), ..ChatOptions::default() };
    let Some(path) = &options.chat_template else {
        settle_effort(&mut chat, tokenizer)?;
        return Ok((chat, tokenizer.chat_template_source().map(str::to_owned)));
    };
    let failed = |what: String| {
        LoadError::Options(format!("--chat-template-file '{}': {what}", path.display()))
    };
    let source = std::fs::read_to_string(path).map_err(|e| failed(e.to_string()))?;
    let template = tokenizer.compile_template(&source).map_err(|e| failed(e.to_string()))?;
    tracing::info!(file = %path.display(), "the chat template of the file takes the place of the model's");
    chat.template = Some(Arc::new(template));
    settle_effort(&mut chat, tokenizer)?;
    Ok((chat, Some(source)))
}

/// The level of `--reasoning-effort` (the chat variable `reasoning_effort`)
/// as the template in effect takes it, by the rule of a request's
/// (`reasoning::effort`): `none` and `off` switch thinking off, a default of
/// OpenAI's or Anthropic's API that the template does not know leaves the
/// template's default (said in the log), and any other level the template
/// refuses refuses the load by name, instead of every request failing.
///
/// A level for a template that reads no effort, or a model that does not
/// think, is left as it was, unused, and the log says so: `--reasoning-effort`
/// of a preset's `[*]` or of the command line applies to every model of the
/// preset, and a model without efforts among them still loads. So does one
/// whose template cannot switch thinking off, asked for `none` or `off`.
fn settle_effort(
    chat: &mut ChatOptions,
    tokenizer: &ares_tokenizer::Tokenizer,
) -> Result<(), LoadError> {
    if !chat.variables.iter().any(|(name, _)| name == "reasoning_effort") {
        return Ok(());
    }
    let format = ares_model::chat::chat_format(tokenizer, chat);
    settle_effort_for(&mut chat.variables, format.thinking.as_ref())
}

/// [`settle_effort`] on the chat variables of a model whose template declares
/// `thinking`.
pub(crate) fn settle_effort_for(
    variables: &mut Vec<(String, ares_api::Json)>,
    thinking: Option<&ares_api::ThinkingFormat>,
) -> Result<(), LoadError> {
    use crate::reasoning::Effort;
    let Some(asked) = variables.iter().rev().find_map(|(name, value)| match value {
        ares_api::Json::String(level) if name == "reasoning_effort" => Some(level.clone()),
        _ => None,
    }) else {
        return Ok(());
    };
    let reads = thinking.is_some_and(|format| format.effort);
    let settled = match crate::reasoning::effort(thinking, &asked) {
        Ok(settled) => settled,
        Err(why) if reads && !crate::reasoning::OFF_EFFORTS.contains(&asked.as_str()) => {
            return Err(LoadError::Options(format!("--reasoning-effort {asked}: {why}")));
        }
        Err(why) => {
            tracing::warn!(effort = %asked, "--reasoning-effort has no effect on this model: {why}");
            return Ok(());
        }
    };
    match settled {
        Effort::Level(_) => return Ok(()),
        Effort::TemplateDefault => tracing::info!(
            effort = %asked,
            "--reasoning-effort: the chat template does not know this level, which is an API's \
             default; the template's own default holds"
        ),
        Effort::Off => {
            variables.retain(|(name, _)| name != "enable_thinking");
            variables.push(("enable_thinking".to_owned(), ares_api::Json::Bool(false)));
            tracing::info!(effort = %asked, "--reasoning-effort: the model does not think");
        }
    }
    variables.retain(|(name, _)| name != "reasoning_effort");
    Ok(())
}

/// The `(path, starting scale)` pairs `options` asks for.
fn lora_files(options: &LoadOptions) -> Vec<(std::path::PathBuf, f32)> {
    options
        .loras
        .iter()
        .map(|l| {
            let scale = if options.lora_init_without_apply { 0.0 } else { l.scale };
            (l.path.clone(), scale)
        })
        .collect()
}

/// The LoRA adapters a load asked for, read and checked against the model before a device is
/// opened. `None` when the load names none.
pub(super) fn lora_set(
    gguf: &Gguf,
    options: &LoadOptions,
) -> Result<Option<Arc<ares_model::lora::LoraSet>>, LoadError> {
    if options.loras.is_empty() {
        return Ok(None);
    }
    let files = lora_files(options);
    let set = ares_model::lora::LoraSet::load(gguf, &files)
        .map_err(|e| super::refuse(format!("--lora: {e}")))?;
    tracing::info!(
        "lora: {} adapter(s), {} pairs, rank up to {}: {}",
        set.adapters.len(),
        set.adapters.iter().map(|a| a.pairs.len()).sum::<usize>(),
        set.max_rank,
        set.adapters
            .iter()
            .map(|a| format!("{} ({})", a.path.display(), a.initial_scale))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(Some(Arc::new(set)))
}

/// Checks the LoRA adapters a load names as [`lora_set`] does, reading only their metadata and
/// tensor entries (no tensor is dequantized), for `--check-preset`.
pub(super) fn lora_check(gguf: &Gguf, options: &LoadOptions) -> Result<(), LoadError> {
    if options.loras.is_empty() {
        return Ok(());
    }
    let files = lora_files(options);
    ares_model::lora::LoraSet::check(gguf, &files)
        .map_err(|e| super::refuse(format!("--lora: {e}")))
}

#[cfg(test)]
mod tests {
    use ares_gguf::GgufBuilder;
    use ares_model::nemochonk::vision::synthetic::Synthetic;

    use super::*;

    /// A pixtral projector opens with the cells `--image-max-tokens` allows and the rows its
    /// break rows add, and is refused for another model's width.
    #[test]
    fn a_pixtral_projector_opens_with_its_cells_and_the_model_width() {
        let dir = crate::load::hub_server::scratch("pixtral-projector");
        let synthetic = Synthetic::small(7);
        let path = dir.join("mmproj.gguf");
        synthetic.write(&path).unwrap();
        let options = LoadOptions {
            mmproj: Some(path),
            backend: Some(Backend::Cuda),
            ..LoadOptions::new("model.gguf")
        };
        let n_out = synthetic.shape.n_out;
        let projector = open_projector(&options, n_out).unwrap().unwrap();
        assert_eq!(projector.kind(), vision::Kind::Pixtral);
        assert_eq!(projector.rows(), (1, 41));
        let limited = LoadOptions { image_max_tokens: Some(8), ..options.clone() };
        let projector = open_projector(&limited, n_out).unwrap().unwrap();
        assert_eq!(projector.rows(), (1, 13));
        let error = open_projector(&options, 99).unwrap_err().to_string();
        assert!(error.contains("it is another model's projector"), "{error}");
    }

    /// The refusal of a file that is no drafter, for a model with an MTP block and one without.
    #[test]
    fn a_file_that_is_no_drafter_is_refused_with_what_the_model_drafts_with() {
        let dir = crate::load::hub_server::scratch("no-drafter");
        let path = dir.join("other.gguf");
        GgufBuilder::new()
            .str("general.architecture", "other")
            .tensor_f32("x", &[4], &[0.0; 4])
            .write(&path)
            .unwrap();
        let options = LoadOptions {
            drafters: Some(vec![Drafter::File(path.clone())]),
            ..LoadOptions::new("model.gguf")
        };
        let of = |name: &str| ares_model::architectures::named(name).unwrap();
        let error = drafter_files(&options, of("qwen35")).err().expect("refused").to_string();
        assert!(
            error.contains(
                "a file of architecture 'other' is no drafter of this model (an MTP block is a \
                 file of architecture 'qwen35-mtp', or of 'qwen35' that holds the block alone; a DFlash drafter is a file of architecture 'dflash')"
            ),
            "{error}"
        );
        let error = drafter_files(&options, of("muse-glimmer")).err().expect("refused").to_string();
        assert!(
            error.contains(
                "(a muse-glimmer model has no MTP block; a DFlash drafter is a file of \
                 architecture 'dflash')"
            ),
            "{error}"
        );
    }
}
