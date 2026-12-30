//! Text to token ids and back for the byte-level BPE vocabularies of GGUF
//! models, and the chat templates that turn a conversation into text.
//!
//! The crate reproduces llama.cpp. A [`Tokenizer`] built from a model file
//! gives the same token ids as `llama-tokenize` for the same text, and the chat
//! templates give the same prompt as `llama-server --jinja`; the tests compare
//! with both. What llama.cpp does with text it was not written for (malformed
//! UTF-8, for example) is reproduced too, because a different id in a prompt is
//! a different model input.
//!
//! ```no_run
//! use ares_gguf::Gguf;
//! use ares_tokenizer::{ChatOptions, EncodeOptions, Message, Tokenizer};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let gguf = Gguf::open("model.gguf")?;
//! let tokenizer = Tokenizer::from_gguf(&gguf)?;
//!
//! // Text a user wrote: the text of control tokens stays text.
//! let ids = tokenizer.encode("Hello, world!", EncodeOptions::default());
//! assert_eq!(tokenizer.decode(&ids, false)?, b"Hello, world!");
//!
//! // A conversation: the template writes the control tokens, which are turned
//! // into tokens when the prompt is encoded.
//! let messages = [Message::new("system", "Be brief."), Message::new("user", "Hi")];
//! let prompt = tokenizer.render_chat(&messages, &[], &ChatOptions::default())?;
//! let ids = tokenizer.encode(&prompt, EncodeOptions { add_special: true, parse_special: true });
//! # Ok(())
//! # }
//! ```
//!
//! # What is supported
//!
//! Only what the engine's models use, and nothing else:
//!
//! - `tokenizer.ggml.model = gpt2`, byte-level BPE, with the pre-tokenizer
//!   `tokenizer.ggml.pre = qwen35` (Qwen3.5, Qwen3.8 and the models built on
//!   them), `qwen4` (Qwen4: the same words, and a word that is a token is
//!   that token, llama.cpp's `ignore_merges`) or `inkling2` (Muse Glimmer:
//!   GPT-4o's words with letters split on their Unicode case, numbers in runs of
//!   three and `ignore_merges`). A model file that names another vocabulary type or
//!   pre-tokenizer gets an [`Error`] that names it; nothing falls back to another one.
//! - Chat templates in the dialect of Jinja that the templates of those models
//!   are written in. A template that uses a filter, test, function, method or
//!   statement outside it is refused by [`ChatTemplate::new`] with the name and
//!   the line, and not run.
//!
//! # Where it differs from llama.cpp
//!
//! - llama.cpp invents a beginning-of-text token (id 11) for a model that has
//!   none; here there is none.
//! - A conversation is rendered, not continued, and its messages are text:
//!   llama.cpp's `continue_final_message`, the prefilling of an assistant
//!   message and images are built above this crate (`ares-model`'s chat code
//!   marks where a prompt ends and where an image's rows go); the variables
//!   `datetime` and `date_string` are not supported, and `strftime_now` stays
//!   undefined, so a template's guarded clock branch is skipped (Muse
//!   Glimmer's `Current date` line is therefore left out).
//! - Muse Glimmer's GGUF asks for a beginning-of-text token and the tokenizer
//!   adds one (dropping the template's duplicate `bos_token`), while
//!   llama.cpp's `inkling2` pre-tokenizer sets `special_bos_id` to null (a
//!   llama.cpp that reads the file's `bos_token_id` back adds the same BOS); a
//!   raw `/completion` prompt that starts with the BOS text gets it twice.
//! - In templates, a few things follow MiniJinja where llama.cpp does something
//!   else: `~` and `+` write floats, lists and mappings their own way; an index
//!   into a string (`s[0]`, `s[-1]`) is by character where llama.cpp indexes
//!   bytes; operators on values of unlike types (`1 < 'a'`, `true + 1`) may
//!   succeed where llama.cpp raises an error; whole numbers above 2^53 are exact
//!   in arithmetic where llama.cpp computes with doubles. (`|length` of a string
//!   counts bytes, as llama.cpp does.) None of this occurs in the templates of
//!   the supported models.
//!
//! # Speed
//!
//! Encoding runs at tens of megabytes per second on one core, more than an order
//! of magnitude faster than llama.cpp's tokenizer. What bounds it is the lookup
//! of merges: most of the time goes into probing a hash table of several
//! megabytes for pairs of tokens.

#![forbid(unsafe_code)]

mod bpe;
mod cache;
mod channels;
mod chat;
mod error;
mod fingerprint;
mod jinja;
mod json;
mod pretok;
mod reasoning;
mod tokenizer;
mod tools;
mod unicode;
#[rustfmt::skip]
mod unicode_table;
mod vocab;

pub use chat::{ChatError, ChatOptions, ChatTemplate, Message};
pub use error::{Error, Result};

/// White space as the templates' `trim` cuts it (Python's `str.isspace()`).
pub fn is_template_space(c: char) -> bool {
    jinja::is_space(c)
}
pub use fingerprint::fingerprint;
pub use tokenizer::{ControlTexts, EncodeOptions, TokenKind, Tokenizer};
pub use vocab::SpecialTokens;
