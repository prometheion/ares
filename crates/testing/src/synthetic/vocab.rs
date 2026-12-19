//! The tokenizers of synthetic model files: the byte-level alphabet both
//! architectures use, the control and user-defined tokens of Qwen3.5's chat
//! template, and the template itself.
//!
//! The chat template in `qwen35/chat_template.jinja` is Qwen's template from
//! <https://huggingface.co/Qwen/Qwen3.5-0.8B> (`chat_template.jinja` at commit
//! 2fc06364715b967f1860aea9cf38778875588b17, Apache-2.0; the license is in
//! `THIRD-PARTY-NOTICES`). The loop over a tool call's argument mapping is the
//! one `Qwen3.5-0.8B-Q4_K_M.gguf` of `unsloth/Qwen3.5-0.8B-GGUF` carries; the
//! rest of the text is that commit's. The credit stays here rather than in the
//! template because a comment in it would change its hash, the name of the
//! golden chat fixture of `crates/tokenizer/tests/golden`.

/// The chat template of Qwen3.5 (the Qwen3.5 files carry it in their
/// metadata), kept as a resource for synthetic byte-level models. Its hash is
/// the name of the golden chat fixture of `crates/tokenizer/tests/golden`.
pub const QWEN35_CHAT_TEMPLATE: &str = include_str!("qwen35/chat_template.jinja");

/// The id of the first token after the 256 bytes of a byte-level vocabulary.
pub const BYTE_TOKENS: usize = 256;

/// The control and user-defined tokens a served byte-level `qwen35` file
/// carries after the 256 bytes: `(text, token_type)`. The types are llama.cpp's:
/// 3 for control tokens, 4 for user-defined tokens the text may spell out.
pub const QWEN35_SPECIAL_TOKENS: &[(&str, i32)] = &[
    ("<|endoftext|>", 3),
    ("<|im_start|>", 3),
    ("<|im_end|>", 3),
    ("<|vision_start|>", 3),
    ("<|vision_end|>", 3),
    ("<|vision_pad|>", 3),
    ("<|image_pad|>", 3),
    ("<|video_pad|>", 3),
    ("<tool_call>", 4),
    ("</tool_call>", 4),
    ("<tool_response>", 4),
    ("</tool_response>", 4),
    ("<think>", 4),
    ("</think>", 4),
    ("yes", 4),
    ("no", 4),
    ("true", 4),
    ("false", 4),
];

/// The smallest byte-level vocabulary of `qwen35` or `qwen4exp`: the 256 bytes
/// and the control tokens of its chat template.
pub const fn byte_vocab_len(specials: &[(&str, i32)]) -> usize {
    BYTE_TOKENS + specials.len()
}

/// GPT-2's byte-level alphabet as one string per byte id: a printable byte is
/// its own character, the others the characters from U+0100 on, in order.
fn byte_text(byte: u8) -> String {
    let printable = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    let moved = (0..byte).filter(|&b| !printable(b)).count() as u32;
    let at = if printable(byte) { u32::from(byte) } else { 0x100 + moved };
    char::from_u32(at).expect("a character of the byte-level alphabet").to_string()
}

/// A byte-level vocabulary of `n_vocab` tokens: the 256 bytes in GPT-2's
/// byte-level alphabet, then control tokens (type 3) `<made N>` up to
/// `n_vocab`. This is the vocabulary of made-up `qwen4exp` files.
pub fn byte_vocabulary(n_vocab: usize) -> (Vec<String>, Vec<i32>) {
    let mut tokens: Vec<String> = (0..=255u8).take(n_vocab).map(byte_text).collect();
    tokens.extend((BYTE_TOKENS..n_vocab).map(|i| format!("<made {i}>")));
    let types = (0..n_vocab).map(|i| if i < BYTE_TOKENS { 1 } else { 3 }).collect();
    (tokens, types)
}

/// The byte-level vocabulary of a served `qwen35` file: the 256 bytes, the
/// control and user-defined tokens of Qwen3.5's template, then `<|extra_N|>`
/// control tokens up to `n_vocab`. Panics when `n_vocab` cannot hold the bytes
/// and the template's tokens.
pub fn qwen35_byte_vocabulary(n_vocab: usize) -> (Vec<String>, Vec<i32>) {
    let needed = byte_vocab_len(QWEN35_SPECIAL_TOKENS);
    assert!(
        n_vocab >= needed,
        "a byte-level qwen35 vocabulary needs at least {needed} tokens, {n_vocab} given"
    );
    let mut tokens: Vec<String> = (0..=255u8).map(byte_text).collect();
    let mut types = vec![1i32; BYTE_TOKENS];
    for &(text, ty) in QWEN35_SPECIAL_TOKENS {
        tokens.push(text.to_owned());
        types.push(ty);
    }
    while tokens.len() < n_vocab {
        tokens.push(format!("<|extra_{}|>", tokens.len()));
        types.push(3);
    }
    (tokens, types)
}

/// The id of the special token with exactly `text` in a `qwen35` byte-level
/// vocabulary.
pub fn qwen35_special_id(text: &str) -> Option<u32> {
    QWEN35_SPECIAL_TOKENS
        .iter()
        .position(|(candidate, _)| *candidate == text)
        .map(|at| (BYTE_TOKENS + at) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_alphabet_is_the_one_of_gpt2() {
        assert_eq!(byte_text(b'!'), "!");
        assert_eq!(byte_text(0x00), "\u{100}");
        assert_eq!(byte_text(b'\n'), "\u{10a}");
        assert_eq!(byte_text(b' '), "\u{120}");
        assert_eq!(byte_text(0xAD), "\u{143}");
    }

    #[test]
    fn a_qwen35_byte_vocabulary_holds_all_specials_and_the_extra_tokens() {
        let (tokens, types) = qwen35_byte_vocabulary(280);
        assert_eq!(tokens.len(), 280);
        assert_eq!(types.len(), 280);
        assert_eq!(qwen35_special_id("<|im_end|>"), Some(258));
        assert_eq!(tokens[258], "<|im_end|>");
        assert_eq!(types[258], 3);
        assert_eq!(qwen35_special_id("<think>"), Some(268));
        assert_eq!(types[268], 4);
        assert_eq!(tokens[280 - 1], "<|extra_279|>");
        assert_eq!(types[280 - 1], 3);
    }
}
