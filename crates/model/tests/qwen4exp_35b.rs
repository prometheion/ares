//! The `qwen4exp` reference on Qwen4-35B-A3B: the sizes its file gives, the greedy answers of
//! the reference to the questions the server's tests ask, the answers an engine wrote judged by
//! the reference, and its MTP block (the one every quant carries as its last layer, and the one
//! in a file of its own). The tests need the model file (two parts, never in the repository) and
//! skip with a message unless it is named:
//!
//! ```sh
//! ARES_TEST_QWEN4_35B=<...>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
//!   cargo test --release -p ares-model --test qwen4exp_35b -- --test-threads=1 --nocapture
//! ```
//!
//! `ARES_TEST_QWEN4_35B_MTP` names the file of the block alone
//! (`mtp-Qwen4-35B-A3B-Q8_0.gguf`), `ARES_TEST_QWEN4_35B_ANSWERS` a file of answers to judge
//! (a question on a line of its own after a line `----`, then the answer: its text, which is
//! encoded again, or its token ids as `ids 1,2,3`).

use ares_gguf::Gguf;
use ares_model::qwen4exp::{
    Config, LogitRows, MtpState, MtpWeights, Reference, SequenceState, Weights,
};
use ares_tokenizer::{ChatOptions, EncodeOptions, Message, Tokenizer};
use common::helpers::{argmax, behind_the_best, is_near_best};

mod common;

/// The questions the server's tests ask, with words one of which a sane answer has.
const QUESTIONS: [(&str, &[&str]); 3] = [
    (
        "Erkl\u{e4}re in drei S\u{e4}tzen, warum der Himmel blau ist.",
        &["licht", "streu", "rayleigh", "wellenl", "atmosph"],
    ),
    (
        "Explain in three sentences why the sky is blue.",
        &["light", "scatter", "rayleigh", "wavelength", "atmosphere"],
    ),
    ("Explain in three sentences how a hash table works.", &["hash", "key", "index", "bucket"]),
];

/// The tokens of the reference's answers that the test writes.
const ANSWERED: usize = 48;

/// The error of the logits of a device's step that makes a near tie for the real model: the
/// bound the tests of the made-up model take for a step (`qwen4exp_runtime`, `LOGIT_ERROR`),
/// which lets a token fall 0.13 of the RMS of the row's logits behind the reference's.
const LOGIT_ERROR: f64 = 4e-2;

struct Model {
    gguf: Gguf,
    tokenizer: Tokenizer,
}

fn model() -> Option<Model> {
    let Some(path) = std::env::var_os("ARES_TEST_QWEN4_35B") else {
        eprintln!("skipped: set ARES_TEST_QWEN4_35B to the first part of Qwen4-35B-A3B's file");
        return None;
    };
    let gguf = Gguf::open(&path).expect("the model file opens");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("the tokenizer");
    Some(Model { gguf, tokenizer })
}

/// The prompt of `question` as the server writes it with `--chat-var enable_thinking=false`.
fn prompt(tokenizer: &Tokenizer, question: &str) -> Vec<u32> {
    let options = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: false,
        ..ChatOptions::default()
    };
    let text = tokenizer
        .render_chat(&[Message::new("user", question)], &[], &options)
        .expect("the model's template");
    assert!(text.ends_with("<|im_start|>assistant\n<think></think>"), "{text:?}");
    tokenizer.encode(text, EncodeOptions { add_special: true, parse_special: true })
}

fn text(tokenizer: &Tokenizer, tokens: &[u32]) -> String {
    String::from_utf8_lossy(&tokenizer.decode(tokens, false).expect("the tokens decode"))
        .into_owned()
}

/// The greedy tokens the reference writes after `prompt`, up to `n` or the end of the turn.
fn answer(reference: &Reference<'_, '_>, config: &Config, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut state = SequenceState::new(config);
    let window = reference.window(&state, prompt, LogitRows::Last).expect("the prompt");
    reference.commit(&mut state, &window, prompt.len()).expect("the prompt's state");
    let mut answer = vec![argmax(window.logits_of(prompt.len() - 1).expect("logits"))];
    while answer.len() < n {
        let last = [answer[answer.len() - 1]];
        let window = reference.window(&state, &last, LogitRows::Last).expect("a token");
        reference.commit(&mut state, &window, 1).expect("its state");
        answer.push(argmax(window.logits_of(0).expect("logits")));
    }
    answer
}

#[test]
fn the_file_has_the_sizes_of_the_model_card() {
    let Some(Model { gguf, .. }) = model() else { return };
    let config = Config::from_gguf(&gguf).expect("config");
    Weights::load(&gguf, &config).expect("weights");
    assert_eq!((config.n_layer, config.n_nextn, config.n_embd, config.n_stream), (40, 1, 2048, 4));
    assert_eq!((config.experts().count, config.experts().used), (256, 8));
    assert_eq!((config.experts().ff, config.experts().shared_ff), (512, 512));
    assert_eq!(config.mixer_rank, 256);
    assert_eq!(config.n_ctx, 1 << 20);
    assert_eq!(config.n_attention_layers(), 10);
    let ngram = config.ngram.as_ref().expect("the model has the n-gram layer");
    assert_eq!((ngram.layers[0].layer, ngram.row_dim), (1, 128));
    assert_eq!(ngram.table_rows, 160_003_584);
}

/// The reference's greedy answers to the questions of the server's tests (with thinking off)
/// are sane, in German and in English; the server's tests take their first sentences.
#[test]
fn the_reference_answers_in_german_and_in_english() {
    let Some(Model { gguf, tokenizer }) = model() else { return };
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).keep_residual(false);
    for (question, words) in QUESTIONS {
        let started = std::time::Instant::now();
        let prompt = prompt(&tokenizer, question);
        let tokens = answer(&reference, &config, &prompt, ANSWERED);
        let said = text(&tokenizer, &tokens);
        eprintln!(
            "REF {question:?}: {said:?} ({} tokens of prompt, {} of answer, {:.0} s)\nIDS {tokens:?}",
            prompt.len(),
            tokens.len(),
            started.elapsed().as_secs_f64()
        );
        let lower = said.to_lowercase();
        assert!(words.iter().any(|w| lower.contains(w)), "{question:?}: {said:?}");
    }
}

/// Answers an engine wrote (`ARES_TEST_QWEN4_35B_ANSWERS`), judged by the reference: read
/// after the question's prompt, every token of an answer is the reference's most likely one
/// at its row or a near tie of it.
#[test]
fn answers_of_an_engine_are_the_references_up_to_near_ties() {
    let Some(Model { gguf, tokenizer }) = model() else { return };
    let Some(file) = std::env::var_os("ARES_TEST_QWEN4_35B_ANSWERS") else {
        eprintln!("skipped: set ARES_TEST_QWEN4_35B_ANSWERS to a file of answers to judge");
        return;
    };
    let answers = std::fs::read_to_string(file).expect("the answers");
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).keep_residual(false);
    let (mut judged, mut beyond) = (0, Vec::new());
    for block in answers.split("----\n").filter(|b| !b.trim().is_empty()) {
        let (question, said) = block.split_once('\n').expect("a question, then its answer");
        let prompt = prompt(&tokenizer, question);
        let said = said.trim_end_matches('\n');
        // The answer's token ids (`ids 1,2,3`), or its text, which is encoded again.
        let tokens = match said.strip_prefix("ids ") {
            Some(ids) => ids.split(',').map(|id| id.trim().parse().expect("a token id")).collect(),
            None => {
                tokenizer.encode(said, EncodeOptions { add_special: false, parse_special: false })
            }
        };
        let all: Vec<u32> = prompt.iter().chain(&tokens).copied().collect();
        let window = reference
            .window(&SequenceState::new(&config), &all, LogitRows::All)
            .expect("the prompt and the answer");
        let (mut worst, mut at, mut ties) = (0.0f64, 0, 0);
        for (i, &token) in tokens.iter().enumerate() {
            let logits = window.logits_of(prompt.len() - 1 + i).expect("logits");
            let behind = behind_the_best(logits, token);
            if behind <= 0.0 {
                continue;
            }
            ties += 1;
            if behind > worst {
                (worst, at) = (behind, i);
            }
            let best = argmax(logits);
            let near = is_near_best(token, logits, LOGIT_ERROR);
            // Log-probabilities, which an engine reports beside its tokens.
            let most = logits.iter().copied().fold(f32::MIN, f32::max);
            let sum: f64 = logits.iter().map(|v| f64::from(v - most).exp()).sum();
            let log_p = |t: u32| f64::from(logits[t as usize] - most) - sum.ln();
            eprintln!(
                "  {question:?}: token {i} {:?} at {:.3}, the reference's {:?} at {:.3} (log p): \
                 {behind:.3} of the RMS behind{}",
                text(&tokenizer, &[token]),
                log_p(token),
                text(&tokenizer, &[best]),
                log_p(best),
                if near { "" } else { ", beyond a near tie" },
            );
            if !near {
                beyond.push(format!("{question:?}, token {i}: {behind:.3}"));
            }
        }
        eprintln!(
            "TIE {question:?}: {} tokens, {ties} of them not the reference's most likely; the \
             furthest behind is token {at} ({:?}), {worst:.3} of the RMS",
            tokens.len(),
            text(&tokenizer, &tokens[at..=at]),
        );
        judged += 1;
    }
    assert!(judged > 0, "the file has answers");
    assert!(
        beyond.is_empty(),
        "tokens of the answers that the reference has further behind its most likely one than a \
         near tie ({:.3} of the RMS): {beyond:?}",
        3.0 * LOGIT_ERROR + 1e-2
    );
}

/// How far the rounding of the devices' integer weight kernels alone moves the reference (#183):
/// the reference with the activations of the quantized products of one part, or of every part,
/// rounded as those kernels round them (int8 with a scale per 32 values,
/// `Reference::round_activations`) against the exact reference, on the prompt of the English
/// question in one window. Prints the residual's relative RMS difference after layers 0, 3,
/// 7, ... 39 (each layer reading the rounded reference's own residual, as a device's run does),
/// the worst layer fed the exact input, and the last row's logits and token.
/// `ARES_TEST_ROUNDED_PARTS` names the variants (`all`, `attention`, `indexer`, `recurrent`,
/// `experts`, `shared`, `head`, `cache` (K and V in `q8`), separated by commas; default all
/// of them);
/// `ARES_TEST_ROUNDED_ANSWERS` names a file the greedy answers of the reference rounding every
/// part are written to, in the form `answers_of_an_engine_are_the_references_up_to_near_ties`
/// reads. Nothing is asserted beyond the numbers being finite: a measurement.
#[test]
fn rounded_activations_against_the_exact_reference() {
    use ares_model::qwen4exp::RoundedPart;
    let Some(Model { gguf, tokenizer }) = model() else { return };
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let exact = Reference::new(&config, &weights);
    let state = SequenceState::new(&config);
    let prompt = prompt(&tokenizer, QUESTIONS[1].0);
    let n = prompt.len();
    let want = exact.window(&state, &prompt, LogitRows::Last).expect("the prompt");
    let want_logits = want.logits_of(n - 1).expect("logits");
    let rel = |got: &[f32], want: &[f32]| {
        let (d, w) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(d, w), (a, b)| {
            (d + f64::from(a - b).powi(2), w + f64::from(*b).powi(2))
        });
        (d / w).sqrt()
    };
    let parts = [
        ("all", RoundedPart::ALL.to_vec()),
        ("attention", vec![RoundedPart::Attention]),
        ("indexer", vec![RoundedPart::Indexer]),
        ("recurrent", vec![RoundedPart::Recurrent]),
        ("experts", vec![RoundedPart::Experts]),
        ("shared", vec![RoundedPart::Shared]),
        ("head", vec![RoundedPart::Head]),
        ("cache", vec![RoundedPart::Cache]),
    ];
    let asked = std::env::var("ARES_TEST_ROUNDED_PARTS").unwrap_or_default();
    for (name, parts) in parts {
        if !asked.is_empty() && !asked.split(',').any(|word| word == name) {
            continue;
        }
        let started = std::time::Instant::now();
        let rounded = Reference::new(&config, &weights).round_activations(&parts);
        let got = rounded.window(&state, &prompt, LogitRows::Last).expect("the prompt");
        let chain: Vec<f64> =
            (0..config.n_layer).map(|l| rel(&got.residual[l], &want.residual[l])).collect();
        // Each layer fed the exact reference's input: the rounding of one layer alone.
        let mut alone = (0.0f64, 0);
        for layer in 0..config.n_layer {
            let input = if layer == 0 {
                let mut r = Vec::with_capacity(n * config.wide());
                for &token in &prompt {
                    let mut row = vec![0.0f32; config.n_embd];
                    weights.token_embd.decode_row(token as usize, &mut row);
                    for _ in 0..config.n_stream {
                        r.extend_from_slice(&row);
                    }
                }
                r
            } else {
                want.residual[layer - 1].clone()
            };
            let out = rounded.block(layer, &state, &prompt, &input);
            let error = rel(&out, &want.residual[layer]);
            if error > alone.0 {
                alone = (error, layer);
            }
        }
        let logits = got.logits_of(n - 1).expect("logits");
        let token = argmax(logits);
        let shown: Vec<String> = [0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
            .iter()
            .filter(|&&l| l < config.n_layer)
            .map(|&l| format!("{l}: {:.3}", chain[l]))
            .collect();
        eprintln!(
            "ROUNDED {name}: residual after layer {}; one layer alone at most {:.2e} (layer {}); \
             the last row's logits {:.2e} off, its token {token} {:?} ({:.3} of the RMS behind), \
             the reference's {} {:?} ({:.0} s)",
            shown.join(", "),
            alone.0,
            alone.1,
            rel(logits, want_logits),
            text(&tokenizer, &[token]),
            behind_the_best(want_logits, token),
            argmax(want_logits),
            text(&tokenizer, &[argmax(want_logits)]),
            started.elapsed().as_secs_f64(),
        );
        assert!(chain.iter().all(|e| e.is_finite()));
    }
    if let Some(file) = std::env::var_os("ARES_TEST_ROUNDED_ANSWERS") {
        let rounded = Reference::new(&config, &weights)
            .round_activations(&RoundedPart::ALL)
            .keep_residual(false);
        let mut out = String::new();
        for (question, _) in QUESTIONS {
            let tokens = answer(&rounded, &config, &crate::prompt(&tokenizer, question), ANSWERED);
            eprintln!("ROUNDED ANSWER {question:?}: {:?}", text(&tokenizer, &tokens));
            let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
            out.push_str(&format!("----\n{question}\nids {}\n", ids.join(",")));
        }
        std::fs::write(file, out).expect("the answers' file");
    }
}

/// The MTP block of the model, as every quant carries it and (`ARES_TEST_QWEN4_35B_MTP`) in a
/// file of its own: fed the trunk's residual of a cell and the token behind it, how often its
/// largest logit is the token the trunk writes one further, on the answer the reference wrote,
/// alone and in chains of three links.
#[test]
fn the_mtp_block_guesses_what_the_trunk_writes() {
    let Some(Model { gguf, tokenizer }) = model() else { return };
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).keep_residual(false);
    let started = std::time::Instant::now();
    let prompt = prompt(&tokenizer, QUESTIONS[2].0);
    let given = prompt.len();
    let tokens: Vec<u32> =
        prompt.iter().copied().chain(answer(&reference, &config, &prompt, ANSWERED)).collect();
    let n = tokens.len();
    let trunk = reference
        .window(&SequenceState::new(&config), &tokens, LogitRows::None)
        .expect("the trunk")
        .trunk_out;
    eprintln!("the trunk, {n} tokens: {:.0} s", started.elapsed().as_secs_f64());
    let wide = config.wide();

    let own = std::env::var_os("ARES_TEST_QWEN4_35B_MTP");
    let own = own.map(|path| Gguf::open(path).expect("the file of the MTP block opens"));
    let files = std::iter::once(("carried", &gguf)).chain(own.as_ref().map(|f| ("own file", f)));
    for (which, file) in files {
        let head = MtpWeights::load(file, &config).expect("the MTP block");
        let cells = n - 1;
        let follow = reference
            .draft_window(
                &head,
                &MtpState::new(),
                &trunk[..cells * wide],
                &tokens[1..],
                LogitRows::All,
            )
            .expect("the block follows");
        let (mut right, mut asked) = (0, 0);
        for cell in given - 2..cells - 1 {
            asked += 1;
            right += usize::from(follow.draft(cell) == Some(tokens[cell + 2]));
        }
        let (mut offered, mut accepted) = ([0usize; 3], [0usize; 3]);
        for cell in given - 2..cells.saturating_sub(3) {
            let mut state = MtpState::new();
            reference.mtp_commit(&mut state, &follow, cell).expect("the cells before");
            let drafts = reference
                .draft_chain(
                    &head,
                    &state,
                    &trunk[cell * wide..(cell + 1) * wide],
                    tokens[cell + 1],
                    3,
                )
                .expect("a chain");
            assert_eq!(Some(drafts[0]), follow.draft(cell), "link 0 is the cell the block follows");
            for (link, draft) in drafts.iter().enumerate() {
                offered[link] += 1;
                if *draft != tokens[cell + 2 + link] {
                    break;
                }
                accepted[link] += 1;
            }
        }
        eprintln!(
            "RES the block ({which}, experts {} / {}): one link right {right} of {asked}; chains \
             of three links accepted {accepted:?} of {offered:?} ({:.0} s)",
            head.layer.moe().gate.ty(),
            head.layer.moe().down.ty(),
            started.elapsed().as_secs_f64()
        );
        // A block that is wired wrongly guesses next to nothing.
        assert!(right * 10 >= asked * 6, "{which}: {right} of {asked} single links are right");
        // Measured 2026-12-06 on UD-Q4_K_XL: the block it carries 35 of 48 single links and
        // [34, 11, 3] of [46, 34, 11] links of chains, the block's own Q8_0 file 37 of 48 and
        // [36, 10, 3] of [46, 36, 10]. A second link after a right first is right a third of the
        // time, where the test of Flash-Next's block asks for half (`qwen4exp_real`, Strata's
        // probe 0.86); whether that is the model's or the chain's is open.
        assert!(accepted[1] * 5 >= offered[1], "{which}: second links {accepted:?} of {offered:?}");
    }
}
