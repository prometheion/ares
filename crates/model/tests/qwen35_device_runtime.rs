//! The device implementation of `qwen35` as the runtime drives it: the
//! synthetic served model on one GPU, and split over two in both ways,
//! through the device threads, the step record and the links.
//!
//! Needs `ARES_TEST_CUDA=1` (CUDA) or `ARES_TEST_VULKAN=1` (Vulkan, one device: the splits
//! are not built there); the split tests need two GPUs. Lines that start with
//! `RES` are the measurements.

use std::sync::{Arc, Mutex, mpsc};

use ares_api::{
    BiasKey, Engine, Event, EventSink, GenerateRequest, LogitBias, LogprobRequest, Message, Prompt,
    RequestId, Role, SamplerKind, Sampling, TokenProbs,
};
use ares_cuda::{Device, Precision, Wire};
use ares_gguf::Gguf;
use ares_gpu::Gpu;
use ares_model::qwen35::device::{
    Layouts, Options, Qwen35, Rows, Scoring, Session, Spread, Wanted,
};
use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_runtime::{GpuConfig, Runtime, RuntimeConfig, TokenFilter};
use ares_sampler::TokenMask;
use common::gpu::{TestDevice, enabled, vulkan_enabled};
use common::helpers::{TokenPick, argmax_lead, log_softmax, pick_of, pick_request};

mod common;

#[path = "common/kv_env.rs"]
mod kv_env;

/// The synthetic served model and two prompts (`german`, `english`) of its
/// vocabulary.
fn model_and_prompts() -> (common::ModelFile, Vec<u32>, Vec<u32>) {
    let path = common::synthetic_qwen35_path();
    let n_vocab = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap().n_vocab;
    (path, common::synthetic_prompt(240, n_vocab, 1), common::synthetic_prompt(240, n_vocab, 2))
}

fn options(precision: Precision) -> Options {
    kv_env::with_env(Options {
        precision,
        max_rows: 64,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    })
}

/// The picks of every prompt row (steps of 16 rows) and 40 greedy tokens.
fn run(session: &mut Session, ids: &[u32]) -> (Vec<(u32, f32)>, Vec<u32>) {
    let mut rows = Vec::new();
    for (i, chunk) in ids.chunks(16).enumerate() {
        let part = Rows {
            slot: 0,
            position: (i * 16) as u32,
            tokens: chunk,
            direct: true,
            wanted: Wanted::All,
        };
        rows.extend(session.step(&[part]).unwrap().iter().map(|p| (p.token, p.logit)));
    }
    let mut generated = vec![rows[ids.len() - 1].0];
    while generated.len() < 40 {
        let token = *generated.last().unwrap();
        let part = Rows {
            slot: 0,
            position: (ids.len() + generated.len() - 1) as u32,
            tokens: &[token],
            direct: true,
            wanted: Wanted::Last,
        };
        generated.push(session.step(&[part]).unwrap()[0].token);
    }
    (rows, generated)
}

/// One device, a tensor split and a layer split of the same model against the
/// CPU reference: every placement picks what the reference picks, up to near
/// ties, and the two cards together write the text one card writes.
#[test]
fn every_placement_agrees_with_the_reference() {
    if enabled() {
        every_placement_agrees_with_the_reference_on::<Device>();
    }
    if vulkan_enabled() {
        every_placement_agrees_with_the_reference_on::<ares_vulkan::Device>();
    }
}

fn every_placement_agrees_with_the_reference_on<D: TestDevice>() {
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let (path, german, english) = model_and_prompts();
    let two = D::count() >= 2;
    if !two {
        eprintln!("one GPU: the splits are not tested");
    }
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    for (language, ids) in [("german", german), ("english", english)] {
        let n = ids.len();
        let n_vocab = c.n_vocab;
        let mut state = SequenceState::new(&c);
        let window = reference.forward(&mut state, &ids, LogitRows::All).unwrap();
        let want: Vec<(u32, f32)> =
            (0..n).map(|r| argmax_lead(window.logits_of(r).unwrap())).collect();
        for precision in [Precision::Exact, Precision::Fast] {
            let mut texts: Vec<(String, Vec<u32>)> = Vec::new();
            let mut placements = vec![("single", Spread::Single, vec![0u32])];
            if two && D::TENSOR_SPLIT {
                placements.push(("tensor", Spread::Tensor(vec![0.625, 0.375]), vec![0, 1]));
                // The attention heads by shares of their own: blocks whose
                // heads are all on the second card, as the rounding is
                // carried, and blocks with heads on both.
                placements.push((
                    "tensor, attention 1:3",
                    Spread::TensorWithAttention(vec![0.625, 0.375], vec![1.0, 3.0]),
                    vec![0, 1],
                ));
            }
            if two {
                placements.push(("layer", Spread::Layer(vec![0.5, 0.5]), vec![0, 1]));
            }
            for (name, spread, ordinals) in placements {
                let (gguf, tokenizer) = common::opened(&path);
                let model = Arc::new(
                    Qwen35::new(gguf, tokenizer, "q", &spread, options(precision), 512).unwrap(),
                );
                let devices: Vec<D> = ordinals.iter().map(|d| D::open(*d)).collect();
                let mut session =
                    Session::start(model.clone(), devices, 1, 512, 256 << 20).unwrap();
                let (rows, generated) = run(&mut session, &ids);
                let agree = rows.iter().zip(&want).filter(|(g, w)| g.0 == w.0).count();
                let widest_miss = rows
                    .iter()
                    .zip(&want)
                    .filter(|(g, w)| g.0 != w.0)
                    .map(|(_, w)| w.1)
                    .fold(0.0f32, f32::max);
                // Every pick is the reference's best, or within 0.5 nats of
                // it; the logit of the pick agrees with the reference's.
                let mut worst_logit = 0.0f64;
                for (r, pick) in rows.iter().enumerate() {
                    let row = window.logits_of(r).unwrap();
                    let exact = row[pick.0 as usize];
                    let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
                        / n_vocab as f64)
                        .sqrt();
                    let error = f64::from(pick.1 - exact).abs() / rms.max(1e-30);
                    worst_logit = worst_logit.max(error);
                    let lp = log_softmax(row);
                    let best = (0..lp.len()).max_by(|&a, &b| lp[a].total_cmp(&lp[b])).unwrap();
                    let gap = lp[best] - lp[pick.0 as usize];
                    assert!(
                        gap <= 0.5,
                        "{language} {name} {precision:?}: row {r}: pick {} {gap:.3} nats behind the reference's best {}",
                        pick.0,
                        want[r].0
                    );
                }
                let weights: Vec<String> = model
                    .reports()
                    .iter()
                    .map(|r| format!("{:.0} MiB", r.weight_bytes as f64 / 1048576.0))
                    .collect();
                eprintln!(
                    "RES {language} {precision:?} {name}: top-1 {agree}/{n} with the reference (widest missed margin {widest_miss:.3}), worst logit relative error {worst_logit:.2e}, weights {}",
                    weights.join(" + ")
                );
                texts.push((name.to_owned(), generated));
            }
            // Both splits again with the prompt in steps of 64 rows cut into groups of 16: under
            // a layer split the two cards then work on different groups of a step at once, under
            // a tensor split each block takes the groups in turn. A step of more than 16 rows
            // says how far it has got as the devices' waits go through it, and has said all of it
            // when it ends (#86); a decode step says nothing.
            let in_groups = [
                ("layer in groups", Spread::Layer(vec![0.5, 0.5])),
                ("tensor in groups", Spread::Tensor(vec![0.625, 0.375])),
            ];
            let runs =
                |spread: &Spread| two && (D::TENSOR_SPLIT || matches!(spread, Spread::Layer(_)));
            for (name, spread) in in_groups.into_iter().filter(|(_, spread)| runs(spread)) {
                let opts = Options { pipeline_rows: 16, ..options(precision) };
                let (gguf, tokenizer) = common::opened(&path);
                let model =
                    Arc::new(Qwen35::new(gguf, tokenizer, "q", &spread, opts, 512).unwrap());
                let devices: Vec<D> = (0..2).map(D::open).collect();
                let mut session = Session::start(model, devices, 1, 512, 256 << 20).unwrap();
                let mut pick = 0;
                for (i, chunk) in ids.chunks(64).enumerate() {
                    let part = Rows {
                        slot: 0,
                        position: (i * 64) as u32,
                        tokens: chunk,
                        direct: true,
                        wanted: Wanted::Last,
                    };
                    pick = session.step(&[part]).unwrap()[0].token;
                    let share = session.last_share();
                    if chunk.len() > 16 {
                        assert_eq!(share, Some(1.0), "{name}: a step of {} rows", chunk.len());
                    }
                }
                let mut generated = vec![pick];
                while generated.len() < 40 {
                    let token = *generated.last().unwrap();
                    let part = Rows {
                        slot: 0,
                        position: (n + generated.len() - 1) as u32,
                        tokens: &[token],
                        direct: true,
                        wanted: Wanted::Last,
                    };
                    generated.push(session.step(&[part]).unwrap()[0].token);
                    assert_eq!(session.last_share(), None, "{name}: a decode step");
                }
                texts.push((name.to_owned(), generated));
            }
            for (name, generated) in &texts[1..] {
                let same = generated.iter().zip(&texts[0].1).take_while(|(a, b)| a == b).count();
                eprintln!(
                    "RES {language} {precision:?} {name}: {same}/40 greedy tokens equal the single device's"
                );
            }
        }
    }
}

/// Two sequences through prompts read beside a decode, decode steps together and draft
/// windows of 2 to 17 rows (one segment and two, steps that run as CUDA graphs and one that
/// launches): every pick with its logit's bits, in the order they came.
fn two_sequences(session: &mut Session, a: &[u32], b: &[u32]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut note = |picks: &[ares_runtime::Pick]| {
        out.extend(picks.iter().map(|p| (p.token, p.logit.to_bits())));
    };
    fn rows(slot: u32, position: usize, tokens: &[u32], direct: bool, wanted: Wanted) -> Rows<'_> {
        Rows { slot, position: position as u32, tokens, direct, wanted }
    }
    // Sequence 0's prompt in steps of 40 rows (launched) and 20 (graphed).
    let picks = session.step(&[rows(0, 0, &a[..40], true, Wanted::Last)]).unwrap().to_vec();
    note(&picks);
    let picks = session.step(&[rows(0, 40, &a[40..60], true, Wanted::Last)]).unwrap().to_vec();
    note(&picks);
    let mut last = [picks[0].token, 0];
    let mut at = [60usize, 0];
    // Sequence 1's prompt in steps of 15 rows, each beside a decode step of sequence 0.
    for chunk in b[..45].chunks(15) {
        let picks = session
            .step(&[
                rows(0, at[0], &last[..1], true, Wanted::Last),
                rows(1, at[1], chunk, true, Wanted::Last),
            ])
            .unwrap()
            .to_vec();
        note(&picks);
        last = [picks[0].token, picks[1].token];
        at = [at[0] + 1, at[1] + chunk.len()];
    }
    // Both decode.
    for _ in 0..6 {
        let (t0, t1) = ([last[0]], [last[1]]);
        let picks = session
            .step(&[
                rows(0, at[0], &t0, true, Wanted::Last),
                rows(1, at[1], &t1, true, Wanted::Last),
            ])
            .unwrap()
            .to_vec();
        note(&picks);
        last = [picks[0].token, picks[1].token];
        at = [at[0] + 1, at[1] + 1];
    }
    // Windows of drafts (the sequence's own text, so some are accepted), one per sequence
    // or one alone: 4 + 4, 8 + 8 (16 rows), 3 + 5, 16 alone, 9 + 8 (17 rows: launched).
    for (n0, n1) in [(4usize, 4usize), (8, 8), (3, 5), (16, 0), (9, 8)] {
        let w0: Vec<u32> =
            std::iter::once(last[0]).chain(a[60..].iter().copied()).take(n0).collect();
        let w1: Vec<u32> =
            std::iter::once(last[1]).chain(b[45..].iter().copied()).take(n1).collect();
        let mut parts = vec![rows(0, at[0], &w0, false, Wanted::All)];
        if n1 > 0 {
            parts.push(rows(1, at[1], &w1, false, Wanted::All));
        }
        let picks = session.step(&parts).unwrap().to_vec();
        note(&picks);
        let accepted = |w: &[u32], picks: &[ares_runtime::Pick]| {
            let mut n = 1;
            while n < w.len() && picks[n - 1].token == w[n] {
                n += 1;
            }
            n
        };
        let k0 = accepted(&w0, &picks[..n0]);
        last[0] = picks[k0 - 1].token;
        at[0] += k0;
        let mut outcome = vec![k0 as u32];
        if n1 > 0 {
            let k1 = accepted(&w1, &picks[n0..]);
            last[1] = picks[n0 + k1 - 1].token;
            at[1] += k1;
            outcome.push(k1 as u32);
        }
        session.accept(&outcome).unwrap();
    }
    out
}

/// The steps of up to 16 rows run their blocks as CUDA graphs (`Options::graphs`), recorded
/// at every step into instances that take the arguments of other steps of the same shape:
/// on every placement, with the merges of the tensor split pushed as f16 and as f32, two
/// sequences at once give the picks and the logits' bits of the same steps launched kernel
/// by kernel. The layouts are fixed: measured at each load, two loads may choose others.
#[test]
fn graphs_give_the_bits_of_their_launches_on_every_placement() {
    // CUDA graphs are CUDA's.
    if enabled() {
        graphs_give_the_bits_of_their_launches_on_every_placement_on::<Device>();
    }
}

fn graphs_give_the_bits_of_their_launches_on_every_placement_on<D: TestDevice>() {
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let (path, a, b) = model_and_prompts();
    assert!(a.len() >= 80 && b.len() >= 70, "prompts of {} and {} tokens", a.len(), b.len());
    let mut placements = vec![("one device", Spread::Single, vec![0u32], Wire::F16)];
    if D::TENSOR_SPLIT && D::count() >= 2 {
        let tensor = Spread::Tensor(vec![0.625, 0.375]);
        placements.push(("tensor split", tensor.clone(), vec![0, 1], Wire::F16));
        placements.push(("tensor split, f32 merges", tensor, vec![0, 1], Wire::F32));
        placements.push((
            "tensor split, attention 1:3",
            Spread::TensorWithAttention(vec![0.625, 0.375], vec![1.0, 3.0]),
            vec![0, 1],
            Wire::F16,
        ));
        placements.push(("layer split", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], Wire::F16));
    } else {
        eprintln!("one device: the splits are skipped");
    }
    for (name, spread, ordinals, wire) in placements {
        for layouts in [Layouts::File, Layouts::Device] {
            let run = |graphs: bool| {
                let opts = Options {
                    layouts,
                    wire,
                    graphs,
                    logit_rows: 32,
                    window_rows: 32,
                    ..options(Precision::Fast)
                };
                let (gguf, tokenizer) = common::opened(&path);
                let model =
                    Arc::new(Qwen35::new(gguf, tokenizer, "q", &spread, opts, 512).unwrap());
                let devices: Vec<D> = ordinals.iter().map(|d| D::open(*d)).collect();
                let mut session = Session::start(model, devices, 2, 512, 256 << 20).unwrap();
                let picks = two_sequences(&mut session, &a, &b);
                (picks, session.graph_counts())
            };
            let (launched, none) = run(false);
            let (graphed, counts) = run(true);
            eprintln!("RES {name}, {layouts:?}: {} picks, graphs {counts:?}", graphed.len());
            assert!(none.iter().all(|c| c.pieces == 0), "{name}: {none:?}");
            assert!(counts.iter().all(|c| c.pieces > 0 && c.failed == 0), "{name}: {counts:?}");
            assert_eq!(launched.len(), graphed.len(), "{name}, {layouts:?}");
            for (i, (l, g)) in launched.iter().zip(&graphed).enumerate() {
                assert_eq!(
                    l, g,
                    "{name}, {layouts:?}: pick {i} differs between launches and graphs"
                );
            }
        }
    }
}

/// A chat answer's text and its `(token, log-probability)` list.
struct Chat {
    text: String,
    logprobs: Vec<TokenPick>,
}

fn ask(runtime: &Runtime, id: u64, question: &str, max_tokens: u32) -> Chat {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let logprobs = Arc::new(Mutex::new(Vec::<TokenPick>::new()));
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
                sampling: Sampling { logprobs: Some(pick_request()), ..Sampling::default() },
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
    Chat {
        text: std::mem::take(&mut *text.lock().unwrap()),
        logprobs: std::mem::take(&mut *logprobs.lock().unwrap()),
    }
}

/// The whole engine: chat requests through the conductor, alone and two at
/// once. (The synthetic served model has no MTP block, so nothing is drafted:
/// the drafts of the next-token and 27B models are checked in
/// `qwen35_mtp_runtime`.)
#[test]
fn the_engine_answers_alone_and_two_at_once() {
    if enabled() {
        the_engine_answers_alone_and_two_at_once_on::<Device>();
    }
    if vulkan_enabled() {
        the_engine_answers_alone_and_two_at_once_on::<ares_vulkan::Device>();
    }
}

fn the_engine_answers_alone_and_two_at_once_on<D: TestDevice>() {
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let path = common::synthetic_qwen35_path();
    let questions = [
        "Z\u{e4}hle von eins bis zwanzig, jede Zahl als Wort in einer eigenen Zeile, und dann noch einmal.",
        "Write the line 'the quick brown fox jumps over the lazy dog' four times, numbered.",
    ];
    let (gguf, tokenizer) = common::opened(&path);
    let model = Arc::new(
        Qwen35::new(gguf, tokenizer, "q", &Spread::Single, options(Precision::Exact), 1024)
            .unwrap(),
    );
    let config =
        RuntimeConfig { pages: 32, cells_per_page: 128, max_slots: 2, ..RuntimeConfig::default() };
    let gpu = GpuConfig::new(&config, &*model);
    let device = D::open(0);
    let runtime = Runtime::start_gpu(model, vec![device], config, gpu).unwrap();
    let mut answers = Vec::new();
    for (i, question) in questions.iter().enumerate() {
        let answer = ask(&runtime, i as u64 + 1, question, 120);
        eprintln!("RES alone: {question}\n--- answer ---\n{}\n---", answer.text);
        assert!(answer.text.chars().count() > 20, "an answer of a few words: {:?}", answer.text);
        answers.push(answer);
    }
    // Both questions again, at once: two sequences share every step.
    let together: Vec<Chat> = std::thread::scope(|scope| {
        let handles: Vec<_> = questions
            .iter()
            .enumerate()
            .map(|(i, question)| {
                let runtime = &runtime;
                scope.spawn(move || ask(runtime, 10 + i as u64, question, 120))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, (alone, shared)) in answers.iter().zip(&together).enumerate() {
        eprintln!(
            "RES two sequences at once: request {i}: {} log-probabilities beside the sequence alone",
            shared.logprobs.len()
        );
        crate::common::helpers::assert_logprobs_close(
            &format!("request {i} next to another"),
            &shared.logprobs,
            &alone.logprobs,
            5e-2,
        );
    }
    if let Some(snapshot) = runtime.snapshot() {
        eprintln!("RES counters: {:?}", snapshot.counters);
    }
    runtime.shutdown();
}

/// The mean host time recording a step (`host X ms recording`) of the profile lines in `lines`
/// whose steps have one row (decode steps of one sequence without drafts).
fn decode_recording_ms(lines: &[String]) -> Option<f64> {
    let values: Vec<f64> = lines
        .iter()
        .filter(|line| line.contains(" steps of 1.0 rows"))
        .filter_map(|line| {
            let after = line.split("; host ").nth(1)?;
            after.split(" ms recording").next()?.parse().ok()
        })
        .collect();
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// #182: the host's time recording a decode step after a long sequence has been through the
/// engine (and left its checkpoints of recurrent state in page-locked RAM) stays near the time
/// of a fresh engine. On an RX 9070 XT through RADV, every import of host pages cost every
/// submission, and a step of one row took 100 ms of the host instead of 4 after a long prompt,
/// until a restart. The synthetic model's checkpoints are smaller than the 27B's: the bound is
/// a third more than fresh, plus 2 ms.
#[test]
fn host_recording_after_a_long_sequence_stays_near_a_fresh_engines() {
    if enabled() {
        host_recording_after_a_long_sequence_stays_near_a_fresh_engines_on::<Device>();
    }
    if vulkan_enabled() {
        host_recording_after_a_long_sequence_stays_near_a_fresh_engines_on::<ares_vulkan::Device>();
    }
}

fn host_recording_after_a_long_sequence_stays_near_a_fresh_engines_on<D: TestDevice>() {
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let path = common::synthetic_qwen35_path();
    let (gguf, tokenizer) = common::opened(&path);
    let model = Arc::new(
        Qwen35::new(gguf, tokenizer, "q", &Spread::Single, options(Precision::Exact), 8192)
            .unwrap(),
    );
    // Checkpoints every 256 cells of a prompt, in up to 2 GiB of RAM: a prompt of some 6000
    // tokens leaves about twenty of them locked.
    let config = RuntimeConfig {
        pages: 64,
        cells_per_page: 128,
        max_slots: 2,
        cache_ram: 2 << 30,
        checkpoint_prompt_interval: 256,
        ..RuntimeConfig::default()
    };
    let lines = Arc::new(Mutex::new(Vec::new()));
    let mut gpu = GpuConfig::new(&config, &*model);
    let sink = lines.clone();
    gpu.profile = Some(ares_runtime::ProfileLog {
        steps: 16,
        top: 0,
        log: Arc::new(move |line| sink.lock().unwrap().push(line)),
    });
    let device = D::open(0);
    let runtime = Runtime::start_gpu(model, vec![device], config, gpu).unwrap();
    let short =
        "Write the line 'the quick brown fox jumps over the lazy dog' four times, numbered.";
    let take = || std::mem::take(&mut *lines.lock().unwrap());
    ask(&runtime, 1, short, 96);
    let fresh = decode_recording_ms(&take()).expect("profile lines of decode steps");
    let repeat = 100;
    let long = "Ein Satz \u{fc}ber das Wetter am Meer, und noch einer dazu. ".repeat(repeat);
    ask(&runtime, 2, &format!("{long}\nWie viele S\u{e4}tze sind das?"), 16);
    take();
    ask(&runtime, 3, "Count from one to forty in words, one per line.", 96);
    let after = decode_recording_ms(&take()).expect("profile lines of decode steps");
    if let Some(snapshot) = runtime.snapshot() {
        eprintln!("RES counters: {:?}", snapshot.counters);
    }
    runtime.shutdown();
    eprintln!(
        "RES host recording a decode step: {fresh:.2} ms fresh, {after:.2} ms after a long sequence"
    );
    assert!(
        after <= fresh * 4.0 / 3.0 + 2.0,
        "a decode step takes the host {after:.2} ms to record after a long sequence, {fresh:.2} \
         ms fresh"
    );
}

/// What a request said and the probabilities it reported.
type Answer = (String, Vec<TokenProbs>);

/// A request with the sampler settings `sampling`, restricted by `filter`
/// when there is one.
fn ask_with(
    runtime: &Runtime,
    id: u64,
    question: &str,
    sampling: Sampling,
    filter: Option<Box<dyn TokenFilter>>,
    max_tokens: u32,
) -> Answer {
    let (tx, rx) = mpsc::channel();
    let said = Arc::new(Mutex::new((String::new(), Vec::new())));
    let sink = {
        let said = said.clone();
        EventSink::new(move |event| {
            match event {
                Event::Logprobs(probs) => said.lock().unwrap().1.extend(probs),
                Event::Progress(_) | Event::Generated(_) => {}
                Event::Text(piece) => said.lock().unwrap().0.push_str(&piece),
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
    let request = GenerateRequest {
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
    };
    match filter {
        Some(filter) => runtime.submit_filtered(request, sink, filter).unwrap(),
        None => runtime.submit(request, sink).unwrap(),
    }
    rx.recv().unwrap().unwrap();
    std::mem::take(&mut *said.lock().unwrap())
}

/// Allows the tokens below 100 000 and, for every other row, only the even ones.
struct Evens(u32);

impl TokenFilter for Evens {
    fn mask(&mut self, reply: &[u32], drafts: &[u32], mask: &mut TokenMask) -> bool {
        let n = reply.len() + drafts.len();
        mask.fill(false);
        for token in (0..self.0).step_by(1 + n % 2) {
            mask.set(token, true);
        }
        true
    }
}

/// The probabilities of an answer that asked for `top` alternatives per token
/// (or for none), and the rule they follow.
fn check_probabilities(name: &str, probs: &[TokenProbs], top: Option<usize>) {
    let Some(top) = top else {
        assert!(probs.is_empty(), "{name}: probabilities nobody asked for");
        return;
    };
    assert!(probs.len() >= 20, "{name}: {} probabilities", probs.len());
    for token in probs {
        assert!(token.logprob <= 0.0 && token.logprob.is_finite(), "{name}: {token:?}");
        let n = token.alternatives.len();
        assert!((1..=top).contains(&n), "{name}: {n} alternatives of at most {top}: {token:?}");
        let best = token.alternatives.iter().map(|a| a.logprob).fold(f32::MIN, f32::max);
        assert!(token.logprob <= best + 1e-6, "{name}: no alternative is more probable: {token:?}");
    }
}

/// Every kind of sampler setting through the whole engine:
/// each answers, and the probabilities that were asked for come with it. (This
/// model has no MTP block, so nothing is drafted; that drafts do not change
/// the answer under these settings is checked on the 27B, in
/// `qwen35_mtp_runtime`.)
#[test]
fn every_kind_of_sampler_setting_answers() {
    if enabled() {
        every_kind_of_sampler_setting_answers_on::<Device>();
    }
    if vulkan_enabled() {
        every_kind_of_sampler_setting_answers_on::<ares_vulkan::Device>();
    }
}

fn every_kind_of_sampler_setting_answers_on<D: TestDevice>() {
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let path = common::synthetic_qwen35_path();
    let question =
        "Write the line 'the quick brown fox jumps over the lazy dog' four times, numbered.";
    let sampled = |f: &dyn Fn(&mut Sampling)| {
        // The synthetic model has no wish to stop: an end token comes up by
        // chance, at about one in a few hundred tokens, and these settings
        // are checked on answers that run on.
        let mut s = Sampling {
            temperature: Some(0.8),
            seed: Some(99),
            ignore_eos: true,
            ..Sampling::default()
        };
        f(&mut s);
        s
    };
    let settings: Vec<(&str, Sampling)> = vec![
        ("nothing set but a temperature", sampled(&|_| {})),
        (
            "penalties",
            sampled(&|s| {
                s.repeat_penalty = Some(1.15);
                s.frequency_penalty = Some(0.2);
                s.presence_penalty = Some(0.1);
                s.repeat_last_n = Some(64);
            }),
        ),
        (
            "dry",
            sampled(&|s| {
                s.dry_multiplier = Some(0.8);
                s.dry_penalty_last_n = Some(128);
            }),
        ),
        (
            "a ban and a bias by text",
            sampled(&|s| {
                s.logit_bias = vec![
                    LogitBias { key: BiasKey::Text(" the".into()), bias: None },
                    LogitBias { key: BiasKey::Text(" fox".into()), bias: Some(2.0) },
                ];
            }),
        ),
        (
            "typical, top-n-sigma, xtc and a dynamic temperature",
            sampled(&|s| {
                s.typical_p = Some(0.9);
                s.top_n_sigma = Some(3.0);
                s.xtc_probability = Some(0.3);
                s.dynatemp_range = Some(0.3);
            }),
        ),
        (
            "an order of its own",
            sampled(&|s| {
                s.top_k = Some(60);
                s.top_p = Some(0.9);
                s.min_p = Some(0.02);
                s.samplers = Some(vec![
                    SamplerKind::Temperature,
                    SamplerKind::MinP,
                    SamplerKind::TopK,
                    SamplerKind::TopP,
                ]);
            }),
        ),
        (
            "the model's own probabilities",
            sampled(&|s| {
                s.top_k = Some(40);
                s.logprobs = Some(LogprobRequest { top: 5, after_chain: false });
            }),
        ),
        (
            "the probabilities after the chain",
            sampled(&|s| {
                s.top_k = Some(40);
                s.top_p = Some(0.9);
                s.logprobs = Some(LogprobRequest { top: 5, after_chain: true });
            }),
        ),
        (
            "greedy with penalties",
            Sampling {
                temperature: Some(0.0),
                repeat_penalty: Some(1.3),
                repeat_last_n: Some(32),
                ignore_eos: true,
                ..Sampling::default()
            },
        ),
        ("mirostat 2", sampled(&|s| s.mirostat = Some(2))),
        ("mirostat 1", sampled(&|s| s.mirostat = Some(1))),
    ];
    let (gguf, tokenizer) = common::opened(&path);
    let model = Arc::new(
        Qwen35::new(gguf, tokenizer, "q", &Spread::Single, options(Precision::Exact), 1024)
            .unwrap(),
    );
    let vocab = ares_runtime::Model::vocab(&*model);
    let config =
        RuntimeConfig { pages: 32, cells_per_page: 128, max_slots: 2, ..RuntimeConfig::default() };
    let gpu = GpuConfig::new(&config, &*model);
    let device = D::open(0);
    let runtime = Runtime::start_gpu(model, vec![device], config, gpu).unwrap();
    for (i, (name, sampling)) in settings.iter().enumerate() {
        let asks = sampling.logprobs.map(|asked| asked.top as usize);
        let (text, probs) =
            ask_with(&runtime, 10 + i as u64, question, sampling.clone(), None, 100);
        eprintln!("RES {name}: {text:?}");
        assert!(text.chars().count() > 20, "{name}: {text:?}");
        check_probabilities(name, &probs, asks);
    }
    let (text, probs) = ask_with(
        &runtime,
        99,
        question,
        sampled(&|s| s.top_k = Some(50)),
        Some(Box::new(Evens(100_000.min(vocab)))),
        60,
    );
    eprintln!("RES a filter: {text:?}");
    assert!(text.chars().count() > 10, "a filter: {text:?}");
    check_probabilities("a filter", &probs, None);
    runtime.shutdown();
}

/// What the rows of a text pick, generated a row at a time and in draft
/// windows, on one placement: both sequences read the same prompt, then the
/// single rows of slot 0 generate `tokens` tokens (each row's pick is the next
/// row's token), and slot 1 verifies windows that draft that text, some with a
/// wrong draft. Returns the rows compared and the windows with a rejected
/// draft; panics where a row of a window does not pick the token of the row
/// alone with the same logit, bit for bit.
fn windows_against_single_rows(
    session: &mut Session,
    what: &str,
    prompt: &[u32],
    tokens: usize,
    longest: usize,
) -> (usize, usize) {
    for slot in 0..2 {
        for (i, chunk) in prompt.chunks(64).enumerate() {
            let part = Rows {
                slot,
                position: (i * 64) as u32,
                tokens: chunk,
                direct: true,
                wanted: Wanted::None,
            };
            session.step(&[part]).unwrap();
        }
    }
    // The text and the pick of every row: row `i` reads `text[i]`.
    let start = prompt.len() as u32;
    let mut text = vec![prompt[prompt.len() - 1]];
    let mut alone = Vec::new();
    for i in 0..tokens {
        let part = Rows {
            slot: 0,
            position: start + i as u32,
            tokens: &text[i..i + 1],
            direct: true,
            wanted: Wanted::Last,
        };
        let pick = session.step(&[part]).unwrap()[0];
        alone.push((pick.token, pick.logit.to_bits()));
        text.push(pick.token);
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ tokens as u64;
    let mut below = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 20) % n as u64) as usize
    };
    let (mut at, mut rejected) = (0usize, 0usize);
    while at < tokens {
        let rows = (2 + below(longest - 1)).min(tokens - at);
        let mut window = text[at..at + rows].to_vec();
        // A wrong draft: the rows from it on do not count.
        let accepted = if rows > 1 && below(3) == 0 {
            let wrong = 1 + below(rows - 1);
            window[wrong] = if window[wrong] == 100 { 101 } else { 100 };
            rejected += 1;
            wrong
        } else {
            rows
        };
        let direct = rows == 1;
        let part = Rows {
            slot: 1,
            position: start + at as u32,
            tokens: &window,
            direct,
            wanted: Wanted::All,
        };
        let picks: Vec<(u32, u32)> =
            session.step(&[part]).unwrap().iter().map(|p| (p.token, p.logit.to_bits())).collect();
        if !direct {
            session.accept(&[accepted as u32]).unwrap();
        }
        for r in 0..accepted {
            assert_eq!(
                picks[r],
                alone[at + r],
                "{what}: row {r} of a window of {rows} rows, {} tokens after the prompt",
                at + r
            );
        }
        at += accepted;
    }
    (tokens, rejected)
}

/// On the real model, in every placement and with every format of K and V, a
/// row of a draft window picks the token of the row alone with the same logit
/// bit for bit, over a few hundred generated tokens: the text does not depend
/// on what was drafted. With the fast kernels, which is how the model is
/// served. The layer split has no MTP block of its own (its drafts would
/// come from the n-gram drafter), which changes nothing for a window: the rows are
/// verified the same way.
#[test]
fn a_row_of_a_draft_window_picks_what_it_picks_alone_on_every_placement() {
    if enabled() {
        a_row_of_a_draft_window_picks_what_it_picks_alone_on::<Device>();
    }
    if vulkan_enabled() {
        a_row_of_a_draft_window_picks_what_it_picks_alone_on::<ares_vulkan::Device>();
    }
}

fn a_row_of_a_draft_window_picks_what_it_picks_alone_on<D: TestDevice>() {
    use ares_cuda::CacheFormat;
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let (path, german, english) = model_and_prompts();
    let mut placements = vec![("one device", Spread::Single, vec![0u32])];
    let two = D::count() >= 2;
    if two && D::TENSOR_SPLIT {
        placements.push(("tensor split", Spread::Tensor(vec![0.625, 0.375]), vec![0, 1]));
        placements.push((
            "tensor split, attention 1:3",
            Spread::TensorWithAttention(vec![0.625, 0.375], vec![1.0, 3.0]),
            vec![0, 1],
        ));
    }
    if two {
        placements.push(("layer split", Spread::Layer(vec![0.5, 0.5]), vec![0, 1]));
    } else {
        eprintln!("one device: the splits are skipped");
    }
    for (name, spread, ordinals) in placements {
        for format in CacheFormat::ALL {
            // The default format at length, the others over fewer tokens; with
            // `q4` far enough for a tile to be converted (after 512 cells).
            let (language, tokens) = match format {
                CacheFormat::Q8 => ("german", 400),
                CacheFormat::Q4 => ("english", 340),
                _ => ("english", 200),
            };
            let prompt = if language == "german" { german.clone() } else { english.clone() };
            let opts = Options { kv: (format, format), logit_rows: 16, ..options(Precision::Fast) };
            let (gguf, tokenizer) = common::opened(&path);
            let model = Arc::new(Qwen35::new(gguf, tokenizer, "q", &spread, opts, 1024).unwrap());
            let devices: Vec<D> = ordinals.iter().map(|d| D::open(*d)).collect();
            let mut session = Session::start(model, devices, 2, 1024, 64 << 20).unwrap();
            let what = format!("{name}, K and V as {format:?}");
            let (rows, rejected) =
                windows_against_single_rows(&mut session, &what, &prompt, tokens, 8);
            eprintln!(
                "RES {what}: {rows} rows of draft windows ({rejected} windows with a rejected \
                 draft) pick what the rows alone pick, bit for bit"
            );
        }
    }
}

/// What one row of a scored step reported.
struct ScoredRow {
    pick: (u32, u32),
    logprobs: ares_sampler::LogprobOut,
    /// The logits named for the row: the text's next token, then the row's
    /// 20 most probable tokens of the step before, the last first.
    named: Vec<f32>,
}

/// `Session::step_scored`, which `qwen35_run --quality` measures with
/// (`docs/dev/experiments/merge-bits.md`). Asked for the 20 most probable
/// tokens and for named logits, a step picks what `Session::step` picks, bit
/// for bit (the three steps of a chunk read the same text in three slots,
/// since a row's recurrent state moves on once it ran); each row's first token
/// is its pick; and each named logit less the
/// log of the softmax's denominator (the pick's logit less its
/// log-probability) is that token's log-probability, in the order the logits
/// were named. On one device, and on the tensor split with the merges as f16
/// (the server's) and as f32 (`Options::wire`, the reference of that
/// measurement): f32 changes logits, and a pick only at a near tie.
#[test]
fn a_scored_step_reports_the_probabilities_of_its_picks() {
    if enabled() {
        a_scored_step_reports_the_probabilities_of_its_picks_on::<Device>();
    }
    if vulkan_enabled() {
        a_scored_step_reports_the_probabilities_of_its_picks_on::<ares_vulkan::Device>();
    }
}

fn a_scored_step_reports_the_probabilities_of_its_picks_on<D: TestDevice>() {
    eprintln!("RES backend {}", <D::Gpu as Gpu>::NAME);
    let (path, _german, ids) = model_and_prompts();
    let mut placements = vec![("one device", Spread::Single, vec![0u32], Wire::F16)];
    if D::TENSOR_SPLIT && D::count() >= 2 {
        let tensor = Spread::Tensor(vec![0.625, 0.375]);
        placements.push(("tensor split, f16 merges", tensor.clone(), vec![0, 1], Wire::F16));
        placements.push(("tensor split, f32 merges", tensor, vec![0, 1], Wire::F32));
    } else {
        eprintln!("one GPU, or no tensor split on this backend: the split is not tested");
    }
    let mut split = Vec::new();
    for (name, spread, ordinals, wire) in placements {
        let (gguf, tokenizer) = common::opened(&path);
        let opts = Options { wire, ..options(Precision::Fast) };
        let model = Arc::new(Qwen35::new(gguf, tokenizer, "q", &spread, opts, 512).unwrap());
        let devices: Vec<D> = ordinals.iter().map(|d| D::open(*d)).collect();
        let mut session = Session::start(model, devices, 3, 512, 256 << 20).unwrap();
        let mut rows: Vec<ScoredRow> = Vec::new();
        for (i, chunk) in ids.chunks(16).enumerate() {
            let at = i * 16;
            let part = |slot| Rows {
                slot,
                position: at as u32,
                tokens: chunk,
                direct: true,
                wanted: Wanted::All,
            };
            let plain: Vec<(u32, u32)> = session
                .step(&[part(0)])
                .unwrap()
                .iter()
                .map(|p| (p.token, p.logit.to_bits()))
                .collect();
            // The same rows in another slot, asked for the most probable tokens.
            let top = session.step_scored(&[part(1)], Scoring { top: 20, scores: &[] }).unwrap();
            let first: Vec<_> = top.logprobs.to_vec();
            assert_eq!(
                top.picks.iter().map(|p| (p.token, p.logit.to_bits())).collect::<Vec<_>>(),
                plain,
                "{name}: the picks of a step asked for tokens, rows {at}.."
            );
            // And in a third, naming the next token and those tokens, the last first.
            let mut named = Vec::new();
            for (r, logprobs) in first.iter().enumerate() {
                named.push((r as u32, ids.get(at + r + 1).copied().unwrap_or(0)));
                named.extend(logprobs.token[..20].iter().rev().map(|t| (r as u32, *t)));
            }
            let scored =
                session.step_scored(&[part(2)], Scoring { top: 20, scores: &named }).unwrap();
            assert_eq!(scored.scores.len(), named.len(), "{name}: rows {at}..");
            for r in 0..chunk.len() {
                let pick = scored.picks[r];
                assert_eq!((pick.token, pick.logit.to_bits()), plain[r], "{name}: row {}", at + r);
                assert_eq!(scored.logprobs[r], first[r], "{name}: row {}", at + r);
                rows.push(ScoredRow {
                    pick: plain[r],
                    logprobs: scored.logprobs[r],
                    named: scored.scores[r * 21..(r + 1) * 21].to_vec(),
                });
            }
        }
        let mut worst = 0.0f32;
        for (r, row) in rows.iter().enumerate() {
            let (pick, lp) = (f32::from_bits(row.pick.1), &row.logprobs);
            assert_eq!(lp.n, 20, "{name}: row {r}");
            assert_eq!(lp.token[0], row.pick.0, "{name}: row {r}: the first token is the pick");
            assert!(lp.logprob[..20].is_sorted_by(|a, b| a >= b), "{name}: row {r}: {lp:?}");
            assert!((lp.chosen - lp.logprob[0]).abs() <= 1e-6, "{name}: row {r}: {lp:?}");
            let logz = pick - lp.chosen;
            for c in 0..20 {
                // The 20 tokens were named the last first, after the next token.
                let logit = row.named[20 - c];
                worst = worst.max((logit - logz - lp.logprob[c]).abs());
                if c == 0 {
                    assert_eq!(logit, pick, "{name}: row {r}: the named logit of the pick");
                }
                if lp.token[c] == ids.get(r + 1).copied().unwrap_or(0) {
                    assert_eq!(row.named[0], logit, "{name}: row {r}: the next token, named twice");
                }
            }
            let mass: f64 = row.named[1..].iter().map(|l| f64::from(l - logz).exp()).sum();
            assert!(mass <= 1.0 + 1e-4, "{name}: row {r}: the 20 tokens hold {mass}");
        }
        assert!(worst < 1e-3, "{name}: a named logit is {worst} off its log-probability");
        eprintln!(
            "RES {name}: {} rows scored, the named logits within {worst:.1e} of the \
             log-probabilities",
            rows.len()
        );
        if matches!(spread, Spread::Tensor(_)) {
            split.push(rows);
        }
    }
    if let [f16, f32] = &split[..] {
        let changed = f16.iter().zip(f32).filter(|(a, b)| a.pick.1 != b.pick.1).count();
        let (mut widest, mut differ) = (0.0f32, 0);
        for (r, (a, b)) in f16.iter().zip(f32).enumerate() {
            if a.pick.0 == b.pick.0 {
                continue;
            }
            differ += 1;
            // f32 is the reference: its margin over f16's pick.
            let lp = &b.logprobs;
            let at = lp.token[..20].iter().position(|t| *t == a.pick.0);
            let margin = at.map_or(f32::INFINITY, |c| lp.logprob[0] - lp.logprob[c]);
            assert!(
                margin < 0.25,
                "row {r}: f16 merges pick another token at a margin of {margin}"
            );
            widest = widest.max(margin);
        }
        assert!(changed > 0, "the f32 merges change no logit: the wire is not taken");
        eprintln!(
            "RES tensor split: the f32 merges change {changed} of {} picks' logits and {differ} \
             picks, at near ties (widest margin {widest:.3})",
            f16.len()
        );
    }
}
