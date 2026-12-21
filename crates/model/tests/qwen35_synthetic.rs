//! The synthetic `qwen35` files as the tokenizer, the reference and the MTP
//! block use them: the byte-level vocabulary and Qwen3.5's template of a
//! served file, and the standalone `qwen35-mtp` file of a tied and an untied
//! model.

mod common;

use ares_gguf::Gguf;
use ares_model::qwen35::{Config, LogitRows, MtpState, Reference, SequenceState, Weights};
use ares_testing::picks::{TokenPick, close};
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

/// The greedy picks of the CPU reference after `prompt`: `n` tokens, each with
/// its log-probability and the 8 most probable tokens at its place (what a
/// server's `n_probs` reports).
fn greedy_picks(path: &std::path::Path, prompt: &[u32], n: usize) -> Vec<TokenPick> {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut state = SequenceState::new(&c);
    let mut window = reference.forward(&mut state, prompt, LogitRows::Last).unwrap();
    let mut row = prompt.len() - 1;
    let mut picks = Vec::new();
    for _ in 0..n {
        let logits = window.logits_of(row).unwrap();
        let lp = common::helpers::log_softmax(logits);
        let mut order: Vec<usize> = (0..lp.len()).collect();
        order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
        picks.push(TokenPick {
            token: order[0] as u32,
            logprob: lp[order[0]] as f32,
            top: order[..8].iter().map(|&t| (t as u32, lp[t] as f32)).collect(),
        });
        window = reference.forward(&mut state, &[order[0] as u32], LogitRows::Last).unwrap();
        row = 0;
    }
    picks
}

/// The comparison of two runs of a request is only worth anything on a model
/// whose answer depends on the whole context. A run that read another earlier
/// text (a cache that restored the wrong pages, a batch that mixed two
/// sequences' state) but the same last tokens must fail it at the limits of the
/// server suites on the model they run, `Shape::served`; the same context, and
/// rounding far inside the limit, pass.
#[test]
fn a_comparison_of_two_runs_fails_for_a_wrong_context_on_the_served_model() {
    const TEXTS: [&str; 5] = [
        "The first bridges were tree trunks laid across streams. Later, builders learned to set \
         stones in arches, and the Romans built aqueducts that still stand.",
        "Station 1 has the code 1234.\nStation 2 has the code 9153.\nStation 3 has the code 2218.\n",
        "Erkl\u{e4}re in drei S\u{e4}tzen, warum der Himmel blau ist. Die Luft streut kurzes Licht.",
        "fn main() { let x = vec![1, 2, 3]; println!(\"{:?}\", x.iter().sum::<i32>()); }",
        "In the nineteenth century, iron and then steel made longer spans possible across rivers.",
    ];
    let dir = TempDir::new("synthetic-wrong-context");
    let path = dir.file("served.gguf", &Synth::new(Spec::served()).bytes());
    let (_, tokenizer) = common::opened(&path);
    let encode = |text: &str| tokenizer.encode(text, EncodeOptions::default());
    let (mut pairs, mut passed) = (0, [0usize; 4]);
    for (i, a) in TEXTS.iter().enumerate() {
        let right = encode(a);
        let tail = right[right.len() - 16..].to_vec();
        let want = greedy_picks(&path, &right, 16);
        // The same context twice: the picks are the same, and rounding well
        // inside the limit does not part them.
        let mut rounded = want.clone();
        for pick in &mut rounded {
            pick.logprob += 1e-3;
            pick.top.iter_mut().for_each(|t| t.1 += 1e-3);
        }
        assert!(close(&want, &want, 1e-4).is_ok() && close(&rounded, &want, 5e-3).is_ok());
        for (j, b) in TEXTS.iter().enumerate().filter(|&(j, _)| j != i) {
            let mut wrong = encode(b);
            wrong.extend_from_slice(&tail);
            let got = greedy_picks(&path, &wrong, 16);
            pairs += 1;
            for (k, limit) in [5e-2, 1e-1, 2e-1, 3e-1].into_iter().enumerate() {
                passed[k] += usize::from(close(&got, &want, limit).is_ok());
            }
            assert!(close(&got, &want, 5e-2).is_err(), "text {i} against {j}: a wrong context");
        }
    }
    eprintln!("RES {pairs} wrong-context pairs pass at 5e-2, 1e-1, 2e-1, 3e-1: {passed:?}");
    assert_eq!(passed, [0, 0, 0, 0], "no pair of {pairs} passes");
}
