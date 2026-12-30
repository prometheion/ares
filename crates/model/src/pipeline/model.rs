//! The half of a pipeline's [`Model`](ares_runtime::Model) impl that both pipelines write the
//! same: what a model is to the text of a request (its card, tokenizer, chat format and images,
//! all [`ModelText`](crate::chat::ModelText)'s), what the prefix cache is told of its pages and
//! checkpoints (from what each device declares, `blocks/slots.rs`), the page entries, and the
//! first part of the state's fingerprint (the files). The rest of an impl is the pipeline's: its
//! rows, splits, links, drafters' rows, the memory it books and its devices.
//!
//! `Model` is the runtime's trait, so its methods cannot come from a trait of this crate: a
//! pipeline's impl takes the text half with [`text_half!`](crate::pipeline::model::text_half),
//! which writes the methods over the impl's field `text`, and calls the functions here for the
//! rest.

use ares_gguf::Gguf;
use ares_runtime::{Durable, PrefixCache};

use crate::blocks::slots::{self, Declared, TAILS_PER_SLOT};

/// The methods of a [`Model`](ares_runtime::Model) impl that answer from its field `text`, a
/// [`ModelText`](crate::chat::ModelText), and the context that is no model's limit of its own.
macro_rules! text_half {
    () => {
        fn card(&self) -> ::ares_api::ModelCard {
            self.text.card()
        }

        fn ends(&self, token: u32) -> bool {
            self.text.ends(token)
        }

        fn encode(&self, prompt: &::ares_api::Prompt) -> Result<Vec<u32>, ::ares_api::EngineError> {
            self.text.encode(prompt)
        }

        fn encode_with_boundaries(
            &self,
            prompt: &::ares_api::Prompt,
            limit: u32,
        ) -> Result<::ares_runtime::EncodedPrompt, ::ares_api::EngineError> {
            self.text.encode_with_boundaries(prompt, limit)
        }

        fn vision(&self) -> Option<::ares_runtime::Vision> {
            self.text.vision()
        }

        fn chat_format(&self) -> Option<::ares_api::ChatFormat> {
            Some(self.text.format.clone())
        }

        fn piece(&self, token: u32, text: &mut Vec<u8>) {
            self.text.piece(token, text);
        }

        fn context(&self) -> ::ares_runtime::ContextSpec {
            ::ares_runtime::ContextSpec::NONE
        }

        fn page_entry(&self, page: u32) -> u32 {
            page | $crate::blocks::PAGE_ENTRY
        }
    };
}
pub(crate) use text_half;

/// What the prefix cache is told of a model whose devices declare `declared`: the bytes of a
/// checkpoint per device, and the tails it keeps per slot.
pub(crate) fn prefix_cache(declared: &[Declared]) -> PrefixCache {
    slots::prefix_cache(declared, Some(TAILS_PER_SLOT))
}

/// What the SSD tier is told of the pages and checkpoints, for pages of `cells_per_page` cells:
/// only the entries' own size can be written and read back.
pub(crate) fn durable(
    declared: &[Declared],
    cells_per_page: u32,
    fingerprint: impl FnOnce() -> Vec<u8>,
) -> Option<Durable> {
    (cells_per_page == ares_gpu::ENTRY_CELLS).then(|| slots::durable(declared, fingerprint()))
}

/// The start of a state fingerprint ([`ares_runtime::Durable::fingerprint`]): the pipeline's
/// tag for the architecture (`name state 1`) and the identity of the model's files (size,
/// header and samples of the weights), and of the drafter's file where its state is part of the
/// state (an MTP block's keys, values and carry). The pipeline adds its settings and how the
/// devices hold the layers.
pub(crate) fn fingerprint_files(name: &str, model: &Gguf, drafter: Option<&Gguf>) -> Vec<u8> {
    let mut out = format!("{name} state 1\0").into_bytes();
    for part in 0..model.n_parts() {
        crate::files::identity(model.path(part as u16), &mut out);
    }
    if let Some(file) = drafter {
        out.extend_from_slice(b"mtp block\0");
        for part in 0..file.n_parts() {
            crate::files::identity(file.path(part as u16), &mut out);
        }
    }
    out
}
