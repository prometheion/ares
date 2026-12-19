//! The model's own drafts through the whole engine.
//!
//! Needs two GPUs (`ARES_TEST_CUDA=1`). The model is the synthetic next-token
//! model unless `ARES_TEST_QWEN38_27B` names the real 27B;
//! `ARES_TEST_DRAFT_VOCAB` names a draft vocabulary (a token id per line).
//! The model is split by tensor over both devices with exact products (the
//! fast kernels are held to the same in `qwen35_windows.rs`,
//! `qwen35_device_runtime.rs` and the server's `tests/real.rs`): a row
//! computes the same in a window of several rows as alone, and the texts can
//! be compared:
//!
//! - the text with the model's own drafts is the text without them, for
//!   the most probable token and for sampled tokens (same seed);
//! - drafts are made on the device and (on the real model) a good share of
//!   them is accepted;
//! - the same with the DFlash drafter (`ARES_TEST_DFLASH_27B` names its file),
//!   alone and next to the MTP block.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};

use ares_api::{
    Engine, Event, EventSink, GenerateRequest, LogprobRequest, Message, Prompt, RequestId, Role,
    Sampling,
};
use ares_cuda::{Device, Precision, Wait, device_count};
use ares_gguf::Gguf;
use ares_model::qwen35::device::{Options, Qwen35, Spread};
use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_runtime::{Counters, GpuConfig, Runtime, RuntimeConfig};
use ares_tokenizer::{ChatOptions, EncodeOptions};
use common::helpers::env_path;

mod common;

#[path = "common/kv_env.rs"]
mod kv_env;

/// A reply's text and its `(token, log-probability)` list.
#[derive(Clone)]
struct Reply {
    text: String,
    logprobs: Vec<(u32, f32)>,
}

fn ask(
    runtime: &Runtime,
    id: u64,
    question: &str,
    mut sampling: Sampling,
    max_tokens: u32,
) -> Reply {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let logprobs = Arc::new(Mutex::new(Vec::<(u32, f32)>::new()));
    if sampling.logprobs.is_none() {
        sampling.logprobs = Some(LogprobRequest { top: 0, after_chain: false });
    }
    let sink = {
        let text = text.clone();
        let logprobs = logprobs.clone();
        EventSink::new(move |event| {
            match event {
                Event::Logprobs(probs) => {
                    logprobs.lock().unwrap().extend(probs.iter().map(|p| (p.token, p.logprob)));
                }
                Event::Progress(_) | Event::Generated(_) => {}
                Event::Text(piece) => text.lock().unwrap().push_str(&piece),
                Event::Done { .. } => {
                    let _ = tx.send(Ok(()));
                }
                Event::Error(error) => {
                    let _ = tx.send(Err(error.to_string()));
                }
            }
            true
        })
    };
    runtime
        .submit(
            GenerateRequest {
                model: "q".into(),
                prompt: Prompt::Chat {
                    messages: vec![Message::new(Role::User, question)],
                    tools: Vec::new(),
                    variables: Vec::new(),
                    continue_final: false,
                },
                sampling,
                max_tokens: Some(max_tokens),
                stop: Vec::new(),
                draft: true,
                cache: true,
                structure: None,
                priority: 0,
                id: RequestId(id),
            },
            sink,
        )
        .unwrap();
    rx.recv().unwrap().unwrap();
    Reply {
        text: std::mem::take(&mut *text.lock().unwrap()),
        logprobs: std::mem::take(&mut *logprobs.lock().unwrap()),
    }
}

/// The answers to `questions`, each with the most probable token and
/// sampled, with at most `drafts` drafts per window; and the counters.
fn answers(
    model: &Path,
    vocabulary: Option<&Arc<[u32]>>,
    drafts: u32,
    questions: &[&str],
) -> (Vec<Reply>, Counters) {
    answers_with(model, vocabulary, drafts, questions, &Drafting::default())
}

/// A draft vocabulary of the one token the model picks second after
/// `question` (the token after its first reply token). With the draft head
/// allowed to pick only that token the chain's first draft is accepted; the
/// test needs an accepted draft to prove the draft path runs end to end.
fn second_token_vocabulary(model: &Path, question: &str) -> Arc<[u32]> {
    let (gguf, tokenizer) = common::opened(model);
    let text = tokenizer
        .render_chat(
            &[ares_tokenizer::Message::new("user", question)],
            &[],
            &ChatOptions::default(),
        )
        .unwrap();
    let prompt = tokenizer.encode(text, EncodeOptions { add_special: true, parse_special: true });
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let mut state = SequenceState::new(&config);
    let window = reference.forward(&mut state, &prompt, LogitRows::Last).unwrap();
    let first = window
        .logits
        .chunks_exact(config.n_vocab)
        .next()
        .unwrap()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let window = reference.forward(&mut state, &[first], LogitRows::Last).unwrap();
    let second =
        window.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    Arc::from(vec![second])
}

/// The drafters of a run and where the model is.
struct Drafting {
    /// The MTP block takes part, the model file's or that of `mtp_file`.
    mtp: bool,
    mtp_file: Option<PathBuf>,
    dflash: Option<Arc<ares_model::dflash::File>>,
    spread: Spread,
}

impl Default for Drafting {
    fn default() -> Self {
        Self { mtp: true, mtp_file: None, dflash: None, spread: Spread::Tensor(vec![0.625, 0.375]) }
    }
}

/// [`answers`] with the drafters and the placement of `drafting`.
fn answers_with(
    model: &Path,
    vocabulary: Option<&Arc<[u32]>>,
    drafts: u32,
    questions: &[&str],
    drafting: &Drafting,
) -> (Vec<Reply>, Counters) {
    let options = kv_env::with_env(Options {
        precision: Precision::Exact,
        max_rows: 128,
        logit_rows: 16,
        window_rows: if drafts > 0 { drafts + 1 } else { 0 },
        draft_vocabulary: vocabulary.cloned(),
        mtp: drafting.mtp,
        mtp_file: drafting.mtp_file.as_ref().map(|path| Arc::new(Gguf::open(path).unwrap())),
        dflash: drafting.dflash.clone(),
        ..Options::default()
    });
    let (gguf, tokenizer) = common::opened(model);
    let model =
        Arc::new(Qwen35::new(gguf, tokenizer, "q", &drafting.spread, options, 1024).unwrap());
    assert_eq!(model.placement().draft.is_some(), drafts > 0);
    let config = RuntimeConfig {
        pages: 20,
        cells_per_page: 128,
        max_slots: 2,
        window_rows: drafts + 1,
        ..RuntimeConfig::default()
    };
    let gpu = GpuConfig::new(&config, &*model);
    let devices =
        vec![Device::open(0, Wait::Block).unwrap(), Device::open(1, Wait::Block).unwrap()];
    let runtime = Runtime::start_gpu(model, devices, config, gpu).unwrap();
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let sampled = Sampling {
        temperature: Some(0.8),
        top_k: Some(20),
        top_p: Some(0.95),
        seed: Some(4711),
        ..Sampling::default()
    };
    let mut texts = Vec::new();
    for (i, question) in questions.iter().enumerate() {
        let id = 3 * i as u64;
        texts.push(ask(&runtime, id + 1, question, greedy.clone(), 48));
        texts.push(ask(&runtime, id + 2, question, sampled.clone(), 48));
        // The same seed gives the same text, whatever ran in the slot before
        // (a request with draft windows leaves steps of other sizes behind).
        let again = ask(&runtime, id + 3, question, sampled.clone(), 48);
        crate::common::helpers::assert_logprobs_close(
            &format!("a sampled answer is not reproducible ({drafts} drafts)"),
            &again.logprobs,
            &texts[2 * i + 1].logprobs,
            1e-4,
        );
    }
    let counters = runtime.snapshot().expect("the engine runs").counters;
    runtime.shutdown();
    (texts, counters)
}

#[test]
fn the_text_with_the_models_own_drafts_is_the_text_without() {
    if !common::gpu::enabled() {
        return;
    }
    let (path, file) = match std::env::var_os("ARES_TEST_QWEN38_27B").map(PathBuf::from) {
        Some(path) => (path, None),
        None => {
            let file = common::synthetic_qwen35_nextn_path();
            let path = file.path().to_owned();
            (path, Some(file))
        }
    };
    let synthetic = file.is_some();
    let model = path.as_path();
    if device_count().unwrap() < 2 {
        eprintln!("skipped: the model needs two devices");
        return;
    }
    let questions = [
        "Erkl\u{e4}re in drei S\u{e4}tzen, warum der Himmel blau ist.",
        "Write a Python function that returns the n-th Fibonacci number.",
    ];
    let mut vocabulary: Option<Arc<[u32]>> = std::env::var_os("ARES_TEST_DRAFT_VOCAB")
        .map(|path| ares_model::files::read_draft_vocabulary(path.as_ref()).unwrap().into());
    if synthetic && vocabulary.is_none() {
        vocabulary = Some(second_token_vocabulary(model, questions[0]));
    }
    let (plain, _) = answers(model, vocabulary.as_ref(), 0, &questions);
    let (drafted, counters) = answers(model, vocabulary.as_ref(), 3, &questions);
    let (tested, accepted) = (counters.drafts_tested_at[1], counters.drafts_accepted_at[1]);
    eprintln!(
        "RES own drafts: {} links in {} steps, {:.2} ms per link; accepted by position {:?} of {:?}; \
         {} tokens in {} steps",
        counters.model_draft_links,
        counters.model_draft_steps,
        counters.model_draft_us as f64 / 1e3 / counters.model_draft_links.max(1) as f64,
        &accepted[..3],
        &tested[..3],
        counters.tokens,
        counters.steps,
    );
    assert_eq!(plain.len(), drafted.len());
    for (i, (a, b)) in plain.iter().zip(&drafted).enumerate() {
        eprintln!(
            "RES answer {i} ({}): {} characters, {} log-probabilities equal the run without drafts",
            if i % 2 == 0 { "most probable" } else { "sampled" },
            a.text.chars().count(),
            a.logprobs.len()
        );
        crate::common::helpers::assert_logprobs_close(
            &format!("answer {i} with the model's own drafts"),
            &b.logprobs,
            &a.logprobs,
            5e-2,
        );
    }
    assert!(counters.model_draft_links > 0, "the model drafted no link: {counters:?}");
    if !synthetic {
        assert!(tested[0] >= 50, "the model drafted: {tested:?}");
        assert!(
            accepted[0] * 3 >= tested[0],
            "a third of the first drafts is accepted: {accepted:?}"
        );
    } else {
        assert!(tested[0] > 0, "the model drafted: {tested:?}");
        assert!(accepted[0] > 0, "a draft was accepted: {accepted:?}");
    }
}

#[test]
fn the_text_with_dflash_drafts_is_the_text_without() {
    if !common::gpu::enabled() {
        return;
    }
    let Some(model) = std::env::var_os("ARES_TEST_QWEN38_27B").map(PathBuf::from) else { return };
    let Some(file) = env_path("ARES_TEST_DFLASH_27B") else { return };
    if device_count().unwrap() < 2 {
        eprintln!("skipped: the 27B needs two devices");
        return;
    }
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let vocabulary: Option<Arc<[u32]>> = std::env::var_os("ARES_TEST_DRAFT_VOCAB")
        .map(|path| ares_model::files::read_draft_vocabulary(path.as_ref()).unwrap().into());
    let questions = [
        "Explain in three sentences why the sky is blue.",
        "Write a Python function that returns the n-th Fibonacci number.",
    ];
    let (plain, _) = answers(&model, vocabulary.as_ref(), 0, &questions);
    for mtp in [false, true] {
        let drafting = Drafting { mtp, dflash: Some(file.clone()), ..Drafting::default() };
        let (drafted, counters) =
            answers_with(&model, vocabulary.as_ref(), 7, &questions, &drafting);
        let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
        eprintln!(
            "RES dflash{}: {} passes, {:.2} ms per drafting step; accepted by position {:?} of \
             {:?}; block accepted {:?} of {:?}; {} tokens in {} steps",
            if mtp { " and MTP block" } else { "" },
            counters.model_draft_steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
            &accepted[..7],
            &tested[..7],
            &counters.drafts_accepted_at[1][..3],
            &counters.drafts_tested_at[1][..3],
            counters.tokens,
            counters.steps,
        );
        assert_eq!(plain.len(), drafted.len());
        for (i, (a, b)) in plain.iter().zip(&drafted).enumerate() {
            eprintln!(
                "RES answer {i}: {} characters, {} log-probabilities equal the run without drafts",
                a.text.chars().count(),
                a.logprobs.len()
            );
            crate::common::helpers::assert_logprobs_close(
                &format!("answer {i} with the DFlash drafts"),
                &b.logprobs,
                &a.logprobs,
                5e-2,
            );
        }
        if !mtp {
            assert!(tested[0] >= 20, "the DFlash drafter drafted: {tested:?}");
            assert!(accepted[0] * 3 >= tested[0], "a third of the first drafts: {accepted:?}");
        }
    }
}

/// The MTP block drafts under a layer split too (on the last device, which
/// holds the head and the final hidden states), and from a file of its own:
/// `ARES_TEST_QWEN35_MTP_FILE` names a file of architecture `qwen35-mtp` with
/// the 27B's block (made from the model file's own, it drafts what that one
/// drafts). The texts with drafts are the texts without in each placement.
#[test]
fn the_text_with_mtp_drafts_is_the_text_without_under_a_layer_split_and_from_a_file() {
    if !common::gpu::enabled() {
        return;
    }
    let (path, file) = match std::env::var_os("ARES_TEST_QWEN38_27B").map(PathBuf::from) {
        Some(path) => (path, None),
        None => {
            let file = common::synthetic_qwen35_nextn_path();
            let path = file.path().to_owned();
            (path, Some(file))
        }
    };
    let synthetic = file.is_some();
    let model = path.as_path();
    if device_count().unwrap() < 2 {
        eprintln!("skipped: the model needs two devices");
        return;
    }
    // `ARES_TEST_QWEN35_MTP_FILE` names the real 27B's block in a file of its
    // own; it has no meaning for the synthetic model.
    let mtp_file = if synthetic {
        None
    } else {
        std::env::var_os("ARES_TEST_QWEN35_MTP_FILE").map(PathBuf::from)
    };
    let questions = [
        "Erkl\u{e4}re in drei S\u{e4}tzen, warum der Himmel blau ist.",
        "Write a Python function that returns the n-th Fibonacci number.",
    ];
    let layer = Spread::Layer(vec![0.5, 0.5]);
    let synthetic_vocabulary = synthetic.then(|| second_token_vocabulary(model, questions[0]));
    let plain_drafting = Drafting { mtp: false, spread: layer.clone(), ..Drafting::default() };
    let (plain, _) = answers_with(model, None, 0, &questions, &plain_drafting);
    let mut runs = vec![("the model file's block", None)];
    runs.extend(mtp_file.map(|file| ("the block of a file of its own", Some(file))));
    let mut accepted_of = Vec::new();
    for (what, file) in runs {
        let drafting = Drafting { mtp_file: file, spread: layer.clone(), ..Drafting::default() };
        let (drafted, counters) =
            answers_with(model, synthetic_vocabulary.as_ref(), 3, &questions, &drafting);
        let (tested, accepted) = (counters.drafts_tested_at[1], counters.drafts_accepted_at[1]);
        eprintln!(
            "RES layer split, {what}: {} links in {} steps, {:.2} ms per link; accepted by \
             position {:?} of {:?}; {} tokens in {} steps",
            counters.model_draft_links,
            counters.model_draft_steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_links.max(1) as f64,
            &accepted[..3],
            &tested[..3],
            counters.tokens,
            counters.steps,
        );
        assert_eq!(plain.len(), drafted.len(), "{what}: answers");
        for (i, (a, b)) in plain.iter().zip(&drafted).enumerate() {
            crate::common::helpers::assert_logprobs_close(
                &format!("{what}: answer {i} under a layer split"),
                &b.logprobs,
                &a.logprobs,
                5e-2,
            );
        }
        assert!(counters.model_draft_links > 0, "the model drafted no link: {counters:?}");
        if !synthetic {
            assert!(tested[0] >= 50, "the model drafted: {tested:?}");
            assert!(accepted[0] * 3 >= tested[0], "a third of the first drafts: {accepted:?}");
        } else {
            assert!(tested[0] > 0, "the model drafted: {tested:?}");
            assert!(accepted[0] > 0, "a draft was accepted ({what}): {accepted:?}");
        }
        accepted_of.push((tested, accepted));
    }
    if let [own, file] = accepted_of.as_slice() {
        assert_eq!(own, file, "the block from a file drafts what the model file's block drafts");
    }
}
