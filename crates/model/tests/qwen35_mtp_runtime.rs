//! The model's own drafts through the whole engine.
//!
//! Needs two GPUs (`ARES_TEST_CUDA=1`). The model is the synthetic next-token
//! model unless `ARES_TEST_QWEN38_27B` names the real 27B;
//! `ARES_TEST_DRAFT_VOCAB` names a draft vocabulary (a token id per line).
//! The model is split by tensor over both devices with exact products (the
//! fast kernels are held to the same in `qwen35_windows.rs`,
//! `qwen35_device_runtime.rs` and the server's `tests/real.rs`): a row
//! computes the same in a window of several rows as alone. On the real model
//! the texts and tokens are compared and are the same; the synthetic model's
//! distributions are flat enough for a near tie to break the other way, so its
//! answers are compared by their picks (a different token must be a near tie
//! of both runs' distributions):
//!
//! - the text with the model's own drafts is the text without them, for
//!   the most probable token and for sampled tokens (same seed);
//! - drafts are made on the device and a good share of them is accepted on the
//!   real model; on the synthetic model, whose random draft head is hardly ever
//!   right, the head may pick only the token the run without drafts wrote
//!   second, so that that draft is accepted;
//! - the same with the DFlash drafter (`ARES_TEST_DFLASH_27B` names its file),
//!   alone and next to the MTP block.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};

use ares_api::{
    Engine, Event, EventSink, GenerateRequest, Message, Prompt, RequestId, Role, Sampling,
};
use ares_cuda::{Device, Precision, Wait, device_count};
use ares_gguf::Gguf;
use ares_model::qwen35::device::{Options, Qwen35, Spread};
use ares_runtime::{Counters, GpuConfig, Runtime, RuntimeConfig};
use ares_tokenizer::EncodeOptions;
use common::helpers::{TokenPick, assert_logprobs_close, env_path, pick_of, pick_request};

mod common;

#[path = "common/kv_env.rs"]
mod kv_env;

/// A reply's text and its `(token, log-probability)` list.
#[derive(Clone)]
struct Reply {
    text: String,
    logprobs: Vec<TokenPick>,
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
    let logprobs = Arc::new(Mutex::new(Vec::<TokenPick>::new()));
    if sampling.logprobs.is_none() {
        sampling.logprobs = Some(pick_request());
    }
    let sink = {
        let text = text.clone();
        let logprobs = logprobs.clone();
        EventSink::new(move |event| {
            match event {
                Event::Logprobs(probs) => {
                    logprobs.lock().unwrap().extend(probs.iter().map(pick_of));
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
                lora: None,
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

/// A draft vocabulary of the one token the run without drafts wrote second in
/// its most probable answer to the first question. With the draft head allowed
/// to pick only that token, the first draft of that answer's second step is
/// accepted, whatever the weights of the head: the test needs an accepted
/// draft to show that the draft path runs end to end, and the run without
/// drafts says which token the engine writes there (not a reference that
/// renders the prompt and breaks ties as the engine may not). A random head is
/// otherwise right so rarely that the scheduler stops drafting after a few
/// tries.
fn second_token(plain: &[Reply]) -> Arc<[u32]> {
    let answer = &plain[0].logprobs;
    assert!(answer.len() >= 2, "the most probable answer has two tokens");
    Arc::from(vec![answer[1].token])
}

/// Checks that the answers `drafted` of a run with drafts are those of the run
/// without them. On a real model the text and the tokens are the same and the
/// log-probabilities agree within `limit`; on the synthetic model, whose
/// distributions are flat, a near tie may be broken the other way, so the
/// tokens are compared the way [`assert_logprobs_close`] does.
#[track_caller]
fn same_answers(what: &str, plain: &[Reply], drafted: &[Reply], exact: bool, limit: f32) {
    assert_eq!(plain.len(), drafted.len(), "{what}: answers");
    for (i, (a, b)) in plain.iter().zip(drafted).enumerate() {
        if exact {
            assert_eq!(a.text, b.text, "{what}: answer {i}: the drafts changed the text");
            let tokens = |r: &Reply| r.logprobs.iter().map(|p| p.token).collect::<Vec<_>>();
            assert_eq!(tokens(a), tokens(b), "{what}: answer {i}: the drafts changed the tokens");
        }
        assert_logprobs_close(&format!("{what}: answer {i}"), &b.logprobs, &a.logprobs, limit);
    }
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
        // Two seeds would part at tokens of one distribution, which passes for a near tie below.
        assert_eq!(again.logprobs.len(), texts[2 * i + 1].logprobs.len(), "the same seed");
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
    let (plain, _) = answers(model, None, 0, &questions);
    if synthetic && vocabulary.is_none() {
        vocabulary = Some(second_token(&plain));
    }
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
    same_answers("the model's own drafts", &plain, &drafted, !synthetic, 5e-2);
    assert!(counters.model_draft_links > 0, "the model drafted no link: {counters:?}");
    if !synthetic {
        assert!(tested[0] >= 50, "the model drafted: {tested:?}");
        assert!(
            accepted[0] * 3 >= tested[0],
            "a third of the first drafts is accepted: {accepted:?}"
        );
    } else {
        // The first draft of the first answer's second step is the token the
        // run without drafts wrote there.
        assert!(tested[0] > 0, "the model drafted: {tested:?}");
        assert!(accepted[0] > 0, "a draft was accepted: {accepted:?} of {tested:?}");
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
        same_answers("the DFlash drafts", &plain, &drafted, true, 5e-2);
        if !mtp {
            assert!(tested[0] >= 20, "the DFlash drafter drafted: {tested:?}");
            assert!(accepted[0] * 3 >= tested[0], "a third of the first drafts: {accepted:?}");
        }
    }
}

/// The text with DFlash drafts is the text without them through the dense pipeline on one
/// Vulkan device (`ARES_TEST_VULKAN`, `ARES_TEST_QWEN38_27B_IQ2` and `ARES_TEST_DFLASH_27B`),
/// greedy, and some drafts are accepted.
#[test]
fn the_text_with_dflash_drafts_is_the_text_without_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let Some(model) = env_path("ARES_TEST_QWEN38_27B_IQ2") else { return };
    let Some(file) = env_path("ARES_TEST_DFLASH_27B") else { return };
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let questions = [
        "Explain in three sentences why the sky is blue.",
        "Erkläre in drei Sätzen, warum der Himmel blau ist.",
        "Write a Python function that returns the n-th Fibonacci number.",
    ];
    let one = (&Spread::Single, vec![device.clone()]);
    let (plain, _) = answers_dense_on(one.clone(), &model, (false, None), 0, 256, (&questions, 48));
    let (drafted, counters) =
        answers_dense_on(one, &model, (false, Some(file)), 7, 256, (&questions, 48));
    let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
    eprintln!(
        "RES dflash on Vulkan: {} passes, {:.2} ms per drafting step; accepted by position {:?} \
         of {:?}; {} tokens in {} steps",
        counters.model_draft_steps,
        counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
        &accepted[..7],
        &tested[..7],
        counters.tokens,
        counters.steps,
    );
    same_answers("the DFlash drafts on Vulkan", &plain, &drafted, true, 5e-2);
    assert!(tested[0] >= 20, "the DFlash drafter drafted on Vulkan: {tested:?}");
    assert!(accepted[0] * 3 >= tested[0], "a third of the first drafts: {accepted:?}");
}

/// Under a layer split the drafters are on the last device: the MTP block, and a DFlash drafter
/// that gets the taps of the layers the first device holds with the rows (`part/handover.rs`).
/// The greedy text of two devices with either, with both and with none is one text, and the
/// DFlash drafter's drafts are accepted as often as on one device, where it reads the taps
/// itself: wrong taps draft wrong tokens, which no text shows. On CUDA (`ARES_TEST_CUDA`) and on
/// Vulkan (`ARES_TEST_VULKAN`), with the 27B in a file one card holds, with its draft block
/// (`ARES_TEST_QWEN38_27B_IQ2`), and its drafter (`ARES_TEST_DFLASH_27B`).
#[test]
fn drafters_under_a_layer_split_draft_what_they_draft_on_one_device() {
    if common::gpu::enabled() {
        drafters_under_a_layer_split_on::<Device>();
    }
    if common::gpu::vulkan_enabled() {
        drafters_under_a_layer_split_on::<ares_vulkan::Device>();
    }
}

fn drafters_under_a_layer_split_on<D: common::gpu::TestDevice>() {
    let Some(model) = env_path("ARES_TEST_QWEN38_27B_IQ2") else { return };
    let Some(file) = env_path("ARES_TEST_DFLASH_27B") else { return };
    if D::count() < 2 {
        eprintln!("skipped: a layer split needs two devices");
        return;
    }
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let has_block = {
        let gguf = Gguf::open(&model).unwrap();
        gguf.u64("qwen35.nextn_predict_layers").is_some_and(|n| n > 0)
    };
    let questions = [
        "Explain in three sentences why the sky is blue.",
        "Write a Python function that returns the n-th Fibonacci number.",
        "Write a bash one-liner that lists the ten largest files below the current directory.",
    ];
    let layer = Spread::Layer(vec![0.6, 0.4]);
    let one = || (&Spread::Single, vec![D::open(0)]);
    let two = || (&layer, vec![D::open(0), D::open(1)]);
    let rate = |c: &Counters| {
        let (tested, accepted) = (&c.drafts_tested_at[2], &c.drafts_accepted_at[2]);
        accepted[..7].iter().sum::<u64>() as f64 / tested[..7].iter().sum::<u64>().max(1) as f64
    };
    let dflash = || (false, Some(file.clone()));
    let whole = Options::default().pipeline_rows;
    let (_, alone) = answers_dense_on(one(), &model, dflash(), 7, whole, (&questions, 48));
    let (plain, _) = answers_dense_on(two(), &model, (false, None), 0, whole, (&questions, 48));
    let (drafted, counters) = answers_dense_on(two(), &model, dflash(), 7, whole, (&questions, 48));
    eprintln!(
        "RES {backend}, DFlash on the last of two devices: {:.3} of the drafts accepted, {:.3} on \
         one device; {} tokens in {} steps, {} on one",
        rate(&counters),
        rate(&alone),
        counters.tokens,
        counters.steps,
        alone.steps,
    );
    same_answers("DFlash under a layer split", &plain, &drafted, true, 5e-2);
    assert!(counters.drafts_tested_at[2][0] >= 20, "{counters:?}");
    assert!((rate(&counters) - rate(&alone)).abs() < 0.1, "{} {}", rate(&counters), rate(&alone));
    if has_block {
        for dflash in [None, Some(file.clone())] {
            let both = dflash.is_some();
            let (drafted, counters) =
                answers_dense_on(two(), &model, (true, dflash), 7, whole, (&questions, 48));
            let (tested, accepted) = (counters.drafts_tested_at[1], counters.drafts_accepted_at[1]);
            eprintln!(
                "RES {backend}, the MTP block on the last of two devices (DFlash beside it: \
                 {both}): accepted {:?} of {:?}; {} tokens in {} steps",
                &accepted[..3],
                &tested[..3],
                counters.tokens,
                counters.steps,
            );
            same_answers("the MTP block under a layer split", &plain, &drafted, true, 5e-2);
            assert!(both || tested[0] >= 20, "the block drafted: {tested:?}");
        }
    }
}

/// The taps of a prompt a layer split hands over in groups: steps of 128 rows go in five groups
/// of 24 and one of 8, so the taps of a wide group go one by one, those of the last are held and
/// go in one run, each has to land at its group's rows, and a step has more parcels than the
/// lane has slots. Taps at the wrong rows change no text, only what is accepted, and where the
/// next tokens follow from the last few not even that: so the replies repeat words without an
/// order, which the drafter finds only at their rows of the prompt. With the files and on the
/// backends of the test above.
#[test]
fn the_taps_of_a_prompt_cut_into_groups_lie_at_their_rows() {
    if common::gpu::enabled() {
        taps_of_a_prompt_in_groups_on::<Device>();
    }
    if common::gpu::vulkan_enabled() {
        taps_of_a_prompt_in_groups_on::<ares_vulkan::Device>();
    }
}

fn taps_of_a_prompt_in_groups_on<D: common::gpu::TestDevice>() {
    let Some(model) = env_path("ARES_TEST_QWEN38_27B_IQ2") else { return };
    let Some(file) = env_path("ARES_TEST_DFLASH_27B") else { return };
    if D::count() < 2 {
        eprintln!("skipped: a layer split needs two devices");
        return;
    }
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let questions = [words(1), words(2), words(3)];
    let questions: Vec<&str> = questions.iter().map(String::as_str).collect();
    let (_, tokenizer) = common::opened(&model);
    for question in &questions {
        let as_text = EncodeOptions { add_special: false, parse_special: false };
        let rows = tokenizer.encode(question, as_text).len();
        assert!((256..1024).contains(&rows), "two steps of 128 rows or more: {rows}");
    }
    let layer = Spread::Layer(vec![0.6, 0.4]);
    let one = (&Spread::Single, vec![D::open(0)]);
    let two = || (&layer, vec![D::open(0), D::open(1)]);
    let dflash = || (false, Some(file.clone()));
    let (_, alone) = answers_dense_on(one, &model, dflash(), 7, 24, (&questions, 192));
    let (plain, _) = answers_dense_on(two(), &model, (false, None), 0, 24, (&questions, 192));
    let (drafted, counters) = answers_dense_on(two(), &model, dflash(), 7, 24, (&questions, 192));
    let rate = |c: &Counters| {
        let (tested, accepted) = (&c.drafts_tested_at[2], &c.drafts_accepted_at[2]);
        accepted[..7].iter().sum::<u64>() as f64 / tested[..7].iter().sum::<u64>().max(1) as f64
    };
    eprintln!(
        "RES {backend}, DFlash behind prompts cut into groups: {:.3} of the drafts accepted, \
         {:.3} on one device; {} tokens in {} steps, {} on one",
        rate(&counters),
        rate(&alone),
        counters.tokens,
        counters.steps,
        alone.steps,
    );
    same_answers("DFlash behind a prompt cut into groups", &plain, &drafted, true, 5e-2);
    assert!(counters.drafts_tested_at[2][0] >= 10, "{counters:?}");
    // Taps that all lie in the first group's rows cost 0.056 with 48 tokens a reply.
    assert!((rate(&counters) - rate(&alone)).abs() < 0.03, "{} {}", rate(&counters), rate(&alone));
}

/// A question whose answer repeats a list of words that follow from nothing before them.
fn words(seed: u64) -> String {
    const WORDS: [&str; 32] = [
        "ledger", "parcel", "window", "tariff", "beacon", "cradle", "socket", "marble", "copper",
        "violin", "harbor", "pepper", "rocket", "saddle", "timber", "velvet", "walnut", "anchor",
        "basket", "candle", "desert", "engine", "falcon", "garden", "hammer", "island", "jacket",
        "kettle", "lantern", "magnet", "needle", "oyster",
    ];
    let mut state = seed;
    let mut list = Vec::new();
    for _ in 0..260 {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963);
        list.push(WORDS[(state >> 40) as usize % WORDS.len()]);
    }
    format!(
        "Repeat this list of words exactly, in the same order, and write nothing else:\n{}",
        list.join(" ")
    )
}

/// The greedy answers to `questions` of the 27B at `model` placed and on devices as `on` says,
/// with the MTP block or not and a DFlash drafter or none (`drafters`), and a long step handed
/// over in groups of `pipeline_rows` rows.
fn answers_dense_on<D: common::gpu::TestDevice>(
    on: (&Spread, Vec<D>),
    model: &Path,
    drafters: (bool, Option<Arc<ares_model::dflash::File>>),
    drafts: u32,
    pipeline_rows: u32,
    (questions, tokens): (&[&str], u32),
) -> (Vec<Reply>, Counters) {
    let options = kv_env::with_env(Options {
        precision: Precision::Exact,
        max_rows: 128,
        pipeline_rows,
        logit_rows: 16,
        window_rows: if drafts > 0 { drafts + 1 } else { 0 },
        mtp: drafters.0,
        dflash: drafters.1,
        ..Options::default()
    });
    let (gguf, tokenizer) = common::opened(model);
    let model = Arc::new(Qwen35::new(gguf, tokenizer, "q", on.0, options, 1024).unwrap());
    assert_eq!(model.placement().draft.is_some(), drafts > 0);
    let config = RuntimeConfig {
        pages: 20,
        cells_per_page: 128,
        max_slots: 2,
        window_rows: drafts + 1,
        ..RuntimeConfig::default()
    };
    let gpu = GpuConfig::new(&config, &*model);
    let runtime = Runtime::start_gpu(model, on.1, config, gpu).unwrap();
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let mut replies = Vec::new();
    for (i, question) in questions.iter().enumerate() {
        replies.push(ask(&runtime, 3 * i as u64 + 1, question, greedy.clone(), tokens));
    }
    let counters = runtime.snapshot().expect("the engine runs").counters;
    runtime.shutdown();
    (replies, counters)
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
    let plain_drafting = Drafting { mtp: false, spread: layer.clone(), ..Drafting::default() };
    let (plain, _) = answers_with(model, None, 0, &questions, &plain_drafting);
    let synthetic_vocabulary = synthetic.then(|| second_token(&plain));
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
        same_answers(&format!("{what} under a layer split"), &plain, &drafted, !synthetic, 5e-2);
        assert!(counters.model_draft_links > 0, "the model drafted no link: {counters:?}");
        if !synthetic {
            assert!(tested[0] >= 50, "the model drafted: {tested:?}");
            assert!(accepted[0] * 3 >= tested[0], "a third of the first drafts: {accepted:?}");
        } else {
            assert!(tested[0] > 0, "the model drafted: {tested:?}");
            assert!(accepted[0] > 0, "a draft was accepted ({what}): {accepted:?} of {tested:?}");
        }
        accepted_of.push((tested, accepted));
    }
    if let [own, file] = accepted_of.as_slice() {
        assert_eq!(own, file, "the block from a file drafts what the model file's block drafts");
    }
}
