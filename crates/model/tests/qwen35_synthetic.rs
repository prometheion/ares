//! The synthetic `qwen35` files as the tokenizer, the reference and the MTP
//! block use them: the byte-level vocabulary and Qwen3.5's template of a
//! served file, and the standalone `qwen35-mtp` file of a tied and an untied
//! model.

mod common;

use ares_gguf::Gguf;
use ares_model::qwen35::{Config, LogitRows, MtpState, Reference, SequenceState, Weights};
use ares_tokenizer::{ChatOptions, EncodeOptions, Message};
use common::{Spec, Synth, TempDir};

/// The byte-level vocabulary and Qwen3.5's chat template of a served synthetic
/// file: the tokenizer reads text with it, and the template is the real one.
#[test]
fn the_byte_level_vocabulary_of_a_synthetic_file_is_a_working_tokenizer() {
    let synth = Synth::new(Spec { byte_vocab: true, n_vocab: 280, ..Spec::default() });
    let dir = TempDir::new("synthetic-tokenizer");
    let (gguf, tokenizer) = common::opened(dir.file("synthetic.gguf", &synth.bytes()));
    assert_eq!(tokenizer.n_tokens(), 280);
    assert!(!tokenizer.adds_bos() && !tokenizer.adds_eos());
    assert!(tokenizer.has_chat_template());
    assert!(tokenizer.chat_template_source().unwrap().contains("<|im_start|>"));
    let id = |text| tokenizer.special_token_id(text).unwrap();
    assert_eq!(tokenizer.special_tokens().eos, Some(id("<|endoftext|>")));
    for text in ["<|im_end|>", "<think>", "<tool_call>"] {
        assert_eq!(
            tokenizer.encode(text, EncodeOptions { add_special: false, parse_special: true }).len(),
            1,
            "{text}"
        );
    }
    // Text in and out, through the bytes of the vocabulary, and a chat through
    // the template.
    let text = "Gr\u{fc}\u{df}e aus K\u{f6}ln: 2 + 2 = 4.";
    let ids = tokenizer.encode(text, EncodeOptions { add_special: true, parse_special: true });
    assert_eq!(tokenizer.decode(&ids, true).unwrap(), text.as_bytes());
    let messages = [Message::new("user", text)];
    let rendered = tokenizer.render_chat(&messages, &[], &ChatOptions::default()).unwrap();
    assert!(rendered.starts_with("<|im_start|>user\n"));
    assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n"));
    // The metadata is still the architecture's configuration.
    let c = Config::from_gguf(&gguf).unwrap();
    assert_eq!((c.n_vocab, c.n_layer, c.n_embd), (280, 8, 64));
}

/// The standalone `qwen35-mtp` file of a tied and an untied model loads as the
/// model's own next-token block and computes the same rows as the model file's
/// block.
#[test]
fn the_standalone_mtp_file_of_a_model_is_the_same_block() {
    for tied in [false, true] {
        let synth = Synth::new(Spec { nextn: true, tied, ..Spec::default() });
        let dir = TempDir::new("synthetic-mtp");
        let (gguf, _) = (Gguf::open(dir.file("model.gguf", &synth.bytes())).unwrap(), ());
        let c = Config::from_gguf(&gguf).unwrap();
        let w = Weights::load(&gguf, &c).unwrap();
        let block = Gguf::open(dir.file("block.gguf", &synth.draft_bytes())).unwrap();
        assert!(ares_model::qwen35::is_mtp_file(&block));
        let from_file = w.clone().with_mtp_file(&block, &c).unwrap();
        let tokens: Vec<u32> = (0..8).map(|i| (i * 11 + 3) % c.n_vocab as u32).collect();
        let hidden = vec![0.25f32; tokens.len() * c.n_embd];
        let state = MtpState::new();

        // The file's block against the model's own block.
        let own = Reference::new(&c, &w);
        let own_rows = own.mtp_rows(&state, &tokens, &hidden, true).unwrap();
        let file_rows =
            Reference::new(&c, &from_file).mtp_rows(&state, &tokens, &hidden, true).unwrap();
        assert_eq!(file_rows.hidden, own_rows.hidden, "tied {tied}");
        assert_eq!(file_rows.logits, own_rows.logits, "tied {tied}");
        assert!(own_rows.logits.iter().all(|v| v.is_finite()), "tied {tied}");

        // The text the file's block drafts from the model's own post-prompt
        // hidden state is the text the model's block drafts.
        let mut seq = SequenceState::new(&c);
        let window = own.forward(&mut seq, &tokens, LogitRows::Last).unwrap();
        let last = tokens.len() - 1;
        let h = window.final_norm[last * c.n_embd..(last + 1) * c.n_embd].to_vec();
        let mut mtp = MtpState::new();
        own.mtp_commit(&mut mtp, &own_rows, tokens.len()).unwrap();
        let next = window
            .logits_of(last)
            .unwrap()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let chain = own.mtp_draft(&mtp, next, &h, 3, None).unwrap();
        let file_chain = Reference::new(&c, &from_file).mtp_draft(&mtp, next, &h, 3, None).unwrap();
        assert_eq!(
            chain.iter().map(|link| link.token).collect::<Vec<_>>(),
            file_chain.iter().map(|link| link.token).collect::<Vec<_>>(),
            "tied {tied}"
        );
    }
}
