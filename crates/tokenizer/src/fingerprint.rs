//! The fingerprint of a model file's tokenizer.
//!
//! The SHA-256 of the values of `tokenizer.ggml.model`, `tokenizer.ggml.pre`,
//! `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type` and
//! `tokenizer.ggml.merges`, in that order and in the encoding of GGUF without
//! the type tags: a string as its length (u64, little-endian) and its bytes, an
//! array as its length (u64) and its elements, a token type as an i32; a key
//! that is missing as a length of 0. A pre-tokenizer that an older converter named otherwise counts
//! by its name of today. Two files with the same fingerprint give
//! every text the same tokens.
//!
//! The draft vocabularies carry it in their header (`# tokenizer: <kind>, <n>
//! tokens, sha256:<hex>`, made by the `draft_vocab` example), and the server
//! compares it with the model's when it reads one.

use std::fmt::Write as _;

use ares_gguf::{Gguf, Value};
use sha2::{Digest, Sha256};

/// The fingerprint of a model file's tokenizer, in lowercase hexadecimal.
pub fn fingerprint(gguf: &Gguf) -> String {
    let mut hash = Sha256::new();
    let mut put = |bytes: &[u8]| {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    put(gguf.str("tokenizer.ggml.model").unwrap_or("").as_bytes());
    let pre = gguf.str("tokenizer.ggml.pre").unwrap_or("");
    put(crate::vocab::current_pre(gguf, pre).as_bytes());
    let array = |key: &str| gguf.get(key).and_then(|value| value.as_array());
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"] {
        let Some(values) = array(key) else {
            hash.update(0u64.to_le_bytes());
            continue;
        };
        hash.update(values.len().to_le_bytes());
        for value in values.iter() {
            match value {
                Value::String(bytes) => {
                    hash.update((bytes.len() as u64).to_le_bytes());
                    hash.update(bytes);
                }
                other => {
                    let number = other.as_i64().and_then(|n| i32::try_from(n).ok());
                    hash.update(number.unwrap_or(i32::MIN).to_le_bytes());
                }
            }
        }
    }
    hash.finalize().iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}
