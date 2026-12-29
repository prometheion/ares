//! What every model reads from its GGUF files the same way: the metadata keys
//! of its architecture (`Keys`, strict: a key that is missing, of the wrong
//! kind or not known is an error), the tensors of its weight table (`Table`,
//! exact: a tensor that is missing, of other dimensions, not decodable or not
//! taken is an error), the stored [`Matrix`] and [`ExpertStack`], the [`FileError`] that names the
//! key or tensor, and what a file is for the fingerprints of what is kept of
//! it on disk (`identity`: the prompt cache's state, the usage profile of the
//! experts; [`fingerprint`]: the drafters written for the model). Each model
//! keeps its own list of keys and tensors and its own checks of how the values
//! fit together. Besides the GGUF files, a draft vocabulary
//! ([`read_draft_vocabulary_for`]).

mod error;
mod keys;
#[cfg(test)]
mod keys_tests;
mod table;

use std::path::Path;

pub use error::FileError;
pub(crate) use keys::Keys;
pub use table::{ExpertPlace, ExpertStack, Matrix};
pub(crate) use table::{Table, vocabulary};

/// The most blocks a model file may declare. Every architecture supported
/// here has far fewer; the bound keeps a crafted `block_count` from forcing
/// huge allocations or loops before the file is checked.
pub(crate) const MAX_BLOCKS: usize = 4096;

/// The token ids of a draft vocabulary file: one per line, blank lines and
/// lines that start with `#` left out. Why not, with the line, when a line is
/// no token id. The header's `tokenizer:` line is not looked at: the server
/// reads a list with [`read_draft_vocabulary_for`], which compares it.
pub fn read_draft_vocabulary(path: &Path) -> Result<Vec<u32>, String> {
    read_list(path).map(|(tokens, _)| tokens)
}

/// The token ids of a draft vocabulary file for the model `model`. A list
/// whose header names a tokenizer (`# tokenizer: <kind>, <n> tokens,
/// sha256:<hex>`, a fingerprint of the GGUF's tokenizer values, see
/// [`ares_tokenizer::fingerprint`]) that is not the model's is refused: its
/// ids are tokens of another vocabulary, and a drafter would propose the wrong
/// ones without a word. A list without that line is read as it stands, as the
/// older lists have none.
pub fn read_draft_vocabulary_for(path: &Path, model: &ares_gguf::Gguf) -> Result<Vec<u32>, String> {
    let (tokens, named) = read_list(path)?;
    if let Some(named) = named {
        let wanted = ares_tokenizer::fingerprint(model);
        match named.rsplit_once("sha256:").map(|(_, hex)| hex.trim()) {
            Some(hex) if hex == wanted => {}
            Some(hex) => {
                return Err(format!(
                    "the list was made for another tokenizer (its header names sha256:{hex}, \
                     this model's is sha256:{wanted}); make it again for this model \
                     (the draft_vocab example, `make`)"
                ));
            }
            None => {
                return Err(format!(
                    "the header line '# tokenizer: {named}' has no 'sha256:' fingerprint, so it \
                     cannot be checked against the model's (sha256:{wanted})"
                ));
            }
        }
    }
    Ok(tokens)
}

/// The ids of a list and the text of its `# tokenizer:` line, if it has one.
fn read_list(path: &Path) -> Result<(Vec<u32>, Option<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read it: {e}"))?;
    let mut tokens = Vec::new();
    let mut tokenizer = None;
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if let Some(named) = line.strip_prefix("# tokenizer:") {
            tokenizer = Some(named.trim().to_owned());
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let token = line.parse::<u32>();
        tokens.push(token.map_err(|_| format!("line {}: '{line}' is not a token id", number + 1))?);
    }
    Ok((tokens, tokenizer))
}

/// The name of a model file, all parts of it, by what it is: 16 hexadecimal digits that are the same
/// wherever the file lies.
pub fn fingerprint(gguf: &ares_gguf::Gguf) -> String {
    crate::drafters::digest(gguf, 16)
}

/// What of a model file goes into a fingerprint: its size, its first bytes
/// (the header, with the model's settings) and samples spread over the rest
/// (the weights). A file that was copied or moved is the same file; reading
/// all of it at every load would take as long as loading it.
pub(crate) fn identity(path: &Path, out: &mut Vec<u8>) {
    use std::os::unix::fs::FileExt;
    const HEAD: usize = 64 << 10;
    const SAMPLE: usize = 4096;
    const SAMPLES: u64 = 16;
    let Ok(file) = std::fs::File::open(path) else { return };
    let len = file.metadata().map_or(0, |meta| meta.len());
    out.extend_from_slice(&len.to_le_bytes());
    let mut buf = vec![0u8; HEAD];
    let got = file.read_at(&mut buf, 0).unwrap_or(0);
    out.extend_from_slice(&buf[..got]);
    for i in 1..=SAMPLES {
        let at = len / (SAMPLES + 1) * i;
        let got = file.read_at(&mut buf[..SAMPLE], at).unwrap_or(0);
        out.extend_from_slice(&buf[..got]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_gguf::GgufBuilder;

    /// A model file with a tokenizer of `tokens` and nothing else.
    fn model(tag: &str, tokens: &[&str]) -> (std::path::PathBuf, ares_gguf::Gguf) {
        let dir = std::env::temp_dir().join(format!("ares-files-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        GgufBuilder::new()
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen35")
            .str_array("tokenizer.ggml.tokens", tokens)
            .i32_array("tokenizer.ggml.token_type", &vec![1; tokens.len()])
            .write(&path)
            .unwrap();
        let gguf = ares_gguf::Gguf::open(&path).unwrap();
        (dir, gguf)
    }

    fn list(dir: &Path, name: &str, header: Option<&str>) -> std::path::PathBuf {
        let mut text = String::from("# Ares draft vocabulary\n");
        if let Some(header) = header {
            text.push_str(&format!("# tokenizer: {header}\n"));
        }
        text.push_str("\n0\n2\n");
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn a_list_made_for_another_tokenizer_is_refused() {
        let (dir, mine) = model("vocabulary", &["a", "b", "c"]);
        let (other_dir, other) = model("vocabulary-other", &["a", "b", "d"]);
        let mine_print = ares_tokenizer::fingerprint(&mine);
        assert_ne!(mine_print, ares_tokenizer::fingerprint(&other));
        let header = |print: &str| format!("gpt2/qwen35, 3 tokens, sha256:{print}");

        // The model's own fingerprint reads; so does a list with no such line.
        let made = list(&dir, "made.txt", Some(&header(&mine_print)));
        assert_eq!(read_draft_vocabulary_for(&made, &mine).unwrap(), vec![0, 2]);
        let plain = list(&dir, "plain.txt", None);
        assert_eq!(read_draft_vocabulary_for(&plain, &mine).unwrap(), vec![0, 2]);

        // Another model's is refused, with both fingerprints in the message.
        let error = read_draft_vocabulary_for(&made, &other).unwrap_err();
        assert!(error.contains("another tokenizer"), "{error}");
        assert!(error.contains(&mine_print), "{error}");
        assert!(error.contains(&ares_tokenizer::fingerprint(&other)), "{error}");
        assert!(!error.contains("  "), "{error}");

        // A line that cannot be checked is refused, not trusted.
        let vague = list(&dir, "vague.txt", Some("gpt2/qwen35, 3 tokens"));
        let error = read_draft_vocabulary_for(&vague, &mine).unwrap_err();
        assert!(error.contains("no 'sha256:' fingerprint"), "{error}");
        assert!(!error.contains("  "), "{error}");

        // The reader that does not look at the header still reads all of them.
        assert_eq!(read_draft_vocabulary(&made).unwrap(), vec![0, 2]);
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(other_dir);
    }

    /// The ready lists of `docs/user/draft-vocab/` name the tokenizer of the
    /// model they were made for: `qwen35-*` of the Qwen3.5/Qwen3.8 family (it reads for the
    /// 27B file), `inkling2-*` of Muse Glimmer, `tekken-*` of Mistral 5 Nano.
    #[test]
    fn the_ready_lists_read_for_the_tokenizer_they_were_made_for() {
        let lists = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/user/draft-vocab");
        for (variable, names) in [
            ("ARES_TEST_QWEN38_27B", ["qwen35-general.txt", "qwen35-en.txt", "qwen35-code.txt"]),
            ("ARES_TEST_MUSE", ["inkling2-general.txt", "inkling2-en.txt", "inkling2-code.txt"]),
            ("ARES_TEST_MISTRAL5_NANO", ["tekken-general.txt", "tekken-en.txt", "tekken-code.txt"]),
        ] {
            let Some(path) = std::env::var_os(variable) else {
                eprintln!("skipped {variable}: not set");
                continue;
            };
            let model = ares_gguf::Gguf::open(&path).unwrap();
            for name in names {
                let tokens = read_draft_vocabulary_for(&lists.join(name), &model)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(tokens.len() > 1000, "{name}");
            }
        }
    }

    #[test]
    fn a_line_that_is_no_token_id_is_named() {
        let (dir, _) = model("vocabulary-line", &["a"]);
        let path = dir.join("bad.txt");
        std::fs::write(&path, "0\n\nx1\n").unwrap();
        assert_eq!(read_draft_vocabulary(&path).unwrap_err(), "line 3: 'x1' is not a token id");
        let _ = std::fs::remove_dir_all(dir);
    }
}
