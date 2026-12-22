//! The dense Qwen4's MTP block on the dense pipeline (`dense/part/block.rs`): a part of one
//! layer of the model's kind beside the part that holds the head, which drafts what the
//! reference's block drafts (`qwen4exp::reference`, `Reference::draft_chain`), on made-up files
//! (T1 at the sizes the kernels take, its block after its layers) within the indexer's dense
//! limit and past it, where the block's rows read the cells its own indexer selects. The GPU
//! tests run with `ARES_TEST_CUDA=1` and on Vulkan with `ARES_TEST_VULKAN=1`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use ares_api::{Engine as _, Event, EventSink, GenerateRequest, Prompt, RequestId, Sampling};
use ares_cuda::{Device, Wait};
use ares_gguf::Gguf;
use ares_model::dense::{
    Dense, DenseArchitecture, DraftBlock, Harness, Options, Placement, Spread,
};
use ares_model::qwen4exp::synthetic::{Shape, Synthetic};
use ares_model::qwen4exp::{
    Architecture, Config, LogitRows, MtpState, MtpWeights, Reference, SequenceState, Weights,
};
use ares_runtime::{GpuConfig, Model, Runtime, RuntimeConfig};

mod common;

/// Writes `bytes` as a model file of its own and opens it.
fn open(name: &str, bytes: &[u8]) -> Gguf {
    let dir = std::env::temp_dir().join("ares-qwen4-dense-mtp");
    std::fs::create_dir_all(&dir).unwrap();
    let path: PathBuf = dir.join(format!("{name}.gguf"));
    // Under a name of this process first: two runs of the tests on one directory for temporary
    // files opened each other's half-written files.
    let own = dir.join(format!("{name}-{}", std::process::id()));
    std::fs::write(&own, bytes).unwrap();
    std::fs::rename(&own, &path).unwrap();
    Gguf::open(&path).unwrap()
}

/// T1 at the kernels' sizes with its block after its layers.
fn model(seed: u64) -> Synthetic {
    Synthetic { shape: Shape::small_dense_kernels(), ..Synthetic::small(seed) }
}

/// A dense file that carries its block gives it to the dense pipeline as a layer of the model's
/// kind, and a file of the block alone does too; a file without a block gives none.
#[test]
fn a_dense_file_gives_its_block_to_the_dense_pipeline_as_a_layer_of_its_own_kind() {
    let model = model(3);
    let with = open("with-block", &model.bytes_merged(None, true));
    let config = Architecture::config(&with).unwrap();
    assert_eq!(config.n_nextn, 1);
    let tensors = Architecture::tensors(&with, &config).unwrap();
    let Some(DraftBlock::Streams(block)) = &tensors.mtp else {
        panic!("the model file's block is a layer of the model's kind");
    };
    assert!(block.layer.streams.is_some(), "the block's halves read the streams");
    assert_eq!(block.inbound.norm_hidden.len(), config.wide());
    assert_eq!(block.inbound.norm_embedding.len(), config.n_embd);
    assert!(block.output_mixer.inject.is_none(), "the final mixer writes nothing back");
    let shape = Architecture::shape(&config);
    let placement = Placement::single(&shape).with_mtp(&shape, None).unwrap();
    assert_eq!(placement.mtp().map(|d| d.device), Some(0));

    let without = open("without-block", &model.bytes());
    let plain = Architecture::config(&without).unwrap();
    assert_eq!(plain.n_nextn, 0);
    assert!(Architecture::tensors(&without, &plain).unwrap().mtp.is_none());
    for (form, bytes) in
        [("named", model.draft_bytes_named(None, false)), ("packed", model.draft_bytes(None))]
    {
        let file = open(&format!("block-{form}"), &bytes);
        let block = Architecture::mtp_file(&file, &config).expect(form);
        assert!(matches!(block, DraftBlock::Streams(_)), "{form}");
    }
}

/// The block on one device drafts the reference's tokens: from the trunk's residuals of a
/// prompt (put on the device as the model's last hidden states), a chain of four links from the
/// next token, for prompts of 1, 2, 9 and 40 tokens within the indexer's dense limit and one past
/// it; every link's draft is the reference's best or a near tie of it (`DRAFT_ERROR`), the
/// reference going on from the device's draft. The block's input, its attention over its own
/// cells (in K and V of its own formats, whose newest tiles its own table names; the cells its
/// indexer selects past the limit), its feed-forward part, its final mixer and the draft head
/// (the first rows of the model's head on the head's part) are the device's.
#[test]
fn the_dense_pipelines_block_drafts_what_the_reference_drafts() {
    let model = model(5);
    let gguf = open("drafts", &model.bytes_merged(None, true));
    let limit = Architecture::config(&gguf).unwrap().indexer.dense_limit();
    let tokens = |n, seed| model.shape.tokens(n, seed);
    if let Some(device) = common::gpu::gpu() {
        block_on(device, "T1", &gguf, &tokens, &[1, 2, 9, 40, limit + 60]);
    }
    if let Some(device) = common::gpu::vulkan() {
        block_on(device, "T1", &gguf, &tokens, &[1, 2, 9, 40, limit + 60]);
    }
}

/// The pieces of the block on one device against the reference's from a state that holds
/// nothing (cell 0, which attends to itself alone): its input from a residual row and a token,
/// its residual after its layer, its final mix.
#[test]
fn the_dense_pipelines_block_computes_the_references_pieces() {
    let model = model(5);
    let gguf = open("pieces", &model.bytes_merged(None, true));
    if let Some(device) = common::gpu::gpu() {
        pieces_on(device, &gguf);
    }
    if let Some(device) = common::gpu::vulkan() {
        pieces_on(device, &gguf);
    }
}

fn pieces_on<D: ares_gpu::GpuDevice>(device: &D, gguf: &Gguf) {
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let config: Config = Architecture::config(gguf).unwrap();
    let weights = Weights::load(gguf, &config).unwrap();
    let head = MtpWeights::load(gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights).keep_residual(true);
    let tensors = Architecture::tensors(gguf, &config).unwrap();
    let shape = Architecture::shape(&config);
    let placement = Placement::single(&shape).with_mtp(&shape, None).unwrap();
    let opts = Options { max_rows: 64, logit_rows: 8, window_rows: 8, ..Options::default() };
    let tokens = model_tokens(&config);
    let window =
        reference.window(&SequenceState::new(&config), &tokens[..7], LogitRows::Last).unwrap();
    let wide = config.wide();
    let rt = &window.trunk_out[5 * wide..6 * wide];
    let token = tokens[6];
    let mut embedding = vec![0f32; config.n_embd];
    weights.token_embd.decode_row(token as usize, &mut embedding);
    let want =
        reference.draft_window(&head, &MtpState::new(), rt, &[token], LogitRows::All).unwrap();
    let mut harness = Harness::<D::Gpu, Architecture>::open_placed(
        device, &shape, &tensors, &placement, &opts, 1, 512,
    )
    .unwrap();
    let [input, out, mix] = harness.mtp_block_probe(0, rt, &embedding).unwrap();
    let off = |a: &[f32], b: &[f32]| {
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let scale = b.iter().map(|v| v.abs()).fold(0f32, f32::max);
        (worst, scale)
    };
    let (i, o, m) = (off(&input, &want.input), off(&out, &want.out), off(&mix, &want.final_mix));
    eprintln!(
        "RES {backend} block pieces at cell 0 (worst difference, largest value): input {i:.3?}, \
         residual after the layer {o:.3?}, final mix {m:.3?}"
    );
    // A second row at cell 1, which reads cell 0 as well.
    let rt1 = &window.trunk_out[6 * wide..7 * wide];
    let token1 = tokens[7];
    let mut embedding1 = vec![0f32; config.n_embd];
    weights.token_embd.decode_row(token1 as usize, &mut embedding1);
    let two_rows = [rt, rt1].concat();
    let both = reference
        .draft_window(&head, &MtpState::new(), &two_rows, &[token, token1], LogitRows::All)
        .unwrap();
    let [_, out1, _] = harness.mtp_block_probe(1, rt1, &embedding1).unwrap();
    let o1 = off(&out1, &both.out[wide..]);
    eprintln!(
        "RES {backend} block pieces at cell 1 after cell 0: residual after the layer {o1:.3?}"
    );
    assert!(o1.0 <= 3e-2 * o1.1.max(1.0), "{backend}: the residual of cell 1 {o1:?}");
    assert!(i.0 <= 1e-2 * i.1.max(1.0), "{backend}: the input {i:?}");
    assert!(o.0 <= 3e-2 * o.1.max(1.0), "{backend}: the residual after the layer {o:?}");
    assert!(m.0 <= 3e-2 * m.1.max(1.0), "{backend}: the final mix {m:?}");
    // What the device says the block takes: its weights among the device's (the block's part
    // keeps its own), and a page of its own cells, which the model's pages hold behind the
    // model's own cells.
    let bytes = harness.part().mtp_bytes().expect("the part holds the block");
    let plain = Harness::<D::Gpu, Architecture>::open_placed(
        device,
        &shape,
        &tensors,
        &Placement::single(&shape),
        &opts,
        1,
        512,
    )
    .unwrap();
    let (with, without) = (harness.part(), plain.part());
    eprintln!(
        "RES {backend} block bytes: weights {} of the device's {} ({} without the block), a \
         page {} B of the model's {} B ({} B without the block)",
        bytes.weights,
        with.weight_bytes(),
        without.weight_bytes(),
        bytes.page,
        with.page_bytes(),
        without.page_bytes()
    );
    assert!(with.weight_bytes() >= without.weight_bytes() + bytes.weights, "{backend}: weights");
    assert!(bytes.page > 0, "{backend}: the block's cells take room in the pages");
    assert!(with.page_bytes() >= without.page_bytes() + bytes.page, "{backend}: a page");
}

/// Tokens of the made-up vocabulary for the pieces' test.
fn model_tokens(config: &Config) -> Vec<u32> {
    (0..8u32).map(|i| (i * 37 + 11) % config.n_vocab as u32).collect()
}

/// [`the_dense_pipelines_block_drafts_what_the_reference_drafts`] for T2 (`Shape::dense_35b`,
/// written in Q4_K by `q4synth OUT dense-35b q4_k` with its block) on CUDA, when
/// `ARES_TEST_QWEN4_T2` names its file: a prompt of 24 tokens (its reference takes minutes).
#[test]
fn t2s_block_drafts_what_the_reference_drafts() {
    let Some(path) = std::env::var_os("ARES_TEST_QWEN4_T2") else {
        eprintln!("skipped: set ARES_TEST_QWEN4_T2 to T2's file");
        return;
    };
    let Some(device) = common::gpu::gpu() else { return };
    let gguf = Gguf::open(std::path::Path::new(&path)).unwrap();
    let shape = Shape::dense_35b();
    block_on(device, "T2", &gguf, &|n, seed| shape.tokens(n, seed), &[24]);
}

/// The block of the model of `gguf` on `device` against the reference's chains, from prompts of
/// the lengths `prompts` (`tokens` writes `n` tokens from a seed).
fn block_on<D: ares_gpu::GpuDevice>(
    device: &D,
    label: &str,
    gguf: &Gguf,
    tokens: &dyn Fn(usize, u64) -> Vec<u32>,
    prompts: &[usize],
) {
    const LINKS: usize = 4;
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let config: Config = Architecture::config(gguf).unwrap();
    let weights = Weights::load(gguf, &config).unwrap();
    let head = MtpWeights::load(gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights).keep_residual(true);
    let tensors = Architecture::tensors(gguf, &config).unwrap();
    let shape = Architecture::shape(&config);
    let placement = Placement::single(&shape).with_mtp(&shape, None).unwrap();
    let (wide, limit) = (config.wide(), config.indexer.dense_limit());
    let opts = Options { max_rows: 64, logit_rows: 8, window_rows: 8, ..Options::default() };
    let mut wrong = Vec::new();
    for &prompt in prompts {
        let tokens = tokens(prompt + 1, 3 + prompt as u64);
        let window = reference
            .window(&SequenceState::new(&config), &tokens[..prompt], LogitRows::Last)
            .unwrap();
        let rt = &window.trunk_out;
        let state = state_before(&reference, &head, (rt, wide), &tokens, prompt);
        let last = &rt[(prompt - 1) * wide..prompt * wide];
        let want = reference.draft_chain(&head, &state, last, tokens[prompt], LINKS).unwrap();

        let mut harness = Harness::<D::Gpu, Architecture>::open_placed(
            device, &shape, &tensors, &placement, &opts, 1, 512,
        )
        .unwrap();
        let bytes = harness.part().mtp_bytes().expect("the part holds the block");
        let mut at = 0;
        while at < prompt {
            let n = (prompt - at).min(opts.max_rows as usize);
            let hidden = &rt[at * wide..(at + n) * wide];
            harness.mtp_follow_hidden(at as u32, &tokens[at..at + n], hidden).unwrap();
            at += n;
        }
        let got = harness.mtp_chain(prompt as u32, tokens[prompt], LINKS).unwrap();
        let first = reference.draft_window(&head, &state, last, &[tokens[prompt]], LogitRows::All);
        let first = first.unwrap();
        let (out, _) = harness.mtp_link(0).unwrap();
        let worst = out.iter().zip(&first.out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = first.out.iter().map(|v| v.abs()).fold(0f32, f32::max);
        eprintln!(
            "RES {backend} {label}: the first link's residual within {worst:.3e} of the \
             reference's (largest {scale:.3e}; {} against {} values)",
            out.len(),
            first.out.len()
        );
        eprintln!(
            "RES {backend} {label} block, prompt {prompt} (dense limit {limit}): device \
             {got:?}, reference {want:?}; block weights {:.2} MiB, K/V and keys {} B a page",
            bytes.weights as f64 / 1048576.0,
            bytes.page,
        );
        let what = format!("{backend} {label}: prompt {prompt}");
        wrong.extend(links_against_the_reference(
            &reference,
            &head,
            &state,
            last,
            tokens[prompt],
            &got,
            None,
            &what,
        ));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The reference block's state after the cells before `at` of `text`, from the reference's
/// residuals `rt` of those cells (`wide` values each): the block's cell `i` pairs the residual of cell `i` with the
/// token of cell `i + 1`, so it holds the cells up to `at - 2`.
fn state_before(
    reference: &Reference<'_, '_>,
    head: &MtpWeights,
    (rt, wide): (&[f32], usize),
    text: &[u32],
    at: usize,
) -> MtpState {
    let mut state = MtpState::new();
    if at > 1 {
        let rows = reference
            .draft_window(head, &state, &rt[..(at - 1) * wide], &text[1..at], LogitRows::None)
            .unwrap();
        reference.mtp_commit(&mut state, &rows, at - 1).unwrap();
    }
    state
}

/// Link by link, the device's drafts `got` of a chain from `token` against the reference's
/// block from `state`, its link 0 reading the residual row `last`: each draft is the
/// reference's most likely token of the block's vocabulary (`vocabulary`, the tokens whose rows
/// of the head are on the block's device; `None`: all of them) or a near tie of it
/// ([`DRAFT_ERROR`]: the block's K and V are in Q4), and the reference goes on from the
/// device's draft. Returns what is wrong.
#[allow(clippy::too_many_arguments)]
fn links_against_the_reference(
    reference: &Reference<'_, '_>,
    head: &MtpWeights,
    state: &MtpState,
    last: &[f32],
    token: u32,
    got: &[u32],
    vocabulary: Option<&[u32]>,
    what: &str,
) -> Vec<String> {
    let want = reference.draft_chain(head, state, last, token, got.len()).unwrap();
    let mut wrong = Vec::new();
    let (mut state, mut rt, mut token) = (state.clone(), last.to_vec(), token);
    for (link, &draft) in got.iter().enumerate() {
        let window = reference.draft_window(head, &state, &rt, &[token], LogitRows::All).unwrap();
        let all = window.logits_of(0).expect("logits");
        // The logits of the block's vocabulary, and the draft's column among them.
        let (logits, column) = match vocabulary {
            None => (all.to_vec(), Some(draft)),
            Some(v) => (
                v.iter().map(|t| all[*t as usize]).collect(),
                v.iter().position(|t| *t == draft).map(|c| c as u32),
            ),
        };
        let Some(column) = column else {
            wrong.push(format!(
                "{what}, link {link}: the device drafts {draft}, not a token of its vocabulary"
            ));
            reference.mtp_commit(&mut state, &window, 1).unwrap();
            (rt, token) = (window.out, draft);
            continue;
        };
        let behind = common::helpers::behind_the_best(&logits, column);
        if !common::helpers::is_near_best(column, &logits, DRAFT_ERROR) {
            wrong.push(format!(
                "{what}, link {link}: the device drafts {draft}, {behind:.3} of the RMS behind \
                 the reference's best ({got:?} against {want:?})"
            ));
        }
        reference.mtp_commit(&mut state, &window, 1).unwrap();
        (rt, token) = (window.out, draft);
    }
    wrong
}

/// The block after the model's own steps on one device, as the runtime drives it: the prompt
/// in steps of the model (`Harness::step`; the last runs the head, the others end without it),
/// then rounds of a step that only drafts (`Harness::mtp_chain`), the window that verifies its
/// drafts (`Harness::step`, not direct) and the window's outcome (`Harness::commit`: two links
/// accepted, all four, none, one). Every chain drafts what the reference's block drafts from
/// the reference's residuals of the same text, link by link ([`links_against_the_reference`]).
/// The block reads its input where the model's step left every stream (the tap of
/// `Part::mtp_follow` after `mtp_after`, which the other chain tests put there by hand) and
/// writes its cells from the rows of a window as far as its outcome says
/// (`Part::commit_windows`), with the prompt within the indexer's dense limit and past it.
#[test]
fn the_dense_pipelines_block_drafts_what_the_reference_drafts_after_the_models_steps() {
    let model = model(5);
    let gguf = open("steps", &model.bytes_merged(None, true));
    let limit = Architecture::config(&gguf).unwrap().indexer.dense_limit();
    let tokens = |n, seed| model.shape.tokens(n, seed);
    if let Some(device) = common::gpu::gpu() {
        steps_on(device, &gguf, &tokens, &[9, limit + 60]);
    }
    if let Some(device) = common::gpu::vulkan() {
        steps_on(device, &gguf, &tokens, &[9, limit + 60]);
    }
}

/// [`the_dense_pipelines_block_drafts_what_the_reference_drafts_after_the_models_steps`] on
/// `device`, for prompts of the lengths `prompts`.
fn steps_on<D: ares_gpu::GpuDevice>(
    device: &D,
    gguf: &Gguf,
    tokens: &dyn Fn(usize, u64) -> Vec<u32>,
    prompts: &[usize],
) {
    use ares_cuda::Segment;
    const LINKS: usize = 4;
    // The rows of each round's window that count: the newest token and the drafts accepted.
    const COUNTED: [u32; 4] = [3, LINKS as u32 + 1, 1, 2];
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    let config: Config = Architecture::config(gguf).unwrap();
    let weights = Weights::load(gguf, &config).unwrap();
    let head = MtpWeights::load(gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights).keep_residual(true);
    let tensors = Architecture::tensors(gguf, &config).unwrap();
    let shape = Architecture::shape(&config);
    let placement = Placement::single(&shape).with_mtp(&shape, None).unwrap();
    let (wide, n_vocab) = (config.wide(), config.n_vocab);
    let opts = Options { max_rows: 64, logit_rows: 8, window_rows: 8, ..Options::default() };
    let mut wrong = Vec::new();
    for &prompt in prompts {
        let mut text = tokens(prompt + 1, 3 + prompt as u64);
        let mut harness = Harness::<D::Gpu, Architecture>::open_placed(
            device, &shape, &tensors, &placement, &opts, 1, 512,
        )
        .unwrap();
        let mut at = 0;
        while at < prompt {
            let n = (prompt - at).min(opts.max_rows as usize);
            let segment =
                [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: at as i32, direct: true }];
            let wanted: &[u32] = if at + n == prompt { &[n as u32 - 1] } else { &[] };
            harness.step(&segment, &text[at..at + n], wanted).unwrap();
            at += n;
        }
        let mut chains = Vec::new();
        for counted in COUNTED {
            let drafts = harness.mtp_chain(at as u32, text[at], LINKS).unwrap();
            assert_eq!(drafts.len(), LINKS, "{backend}: prompt {prompt}, cell {at}: a whole chain");
            let mut window = vec![text[at]];
            window.extend(&drafts);
            chains.push((at, drafts));
            let n = window.len();
            let segment =
                [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: at as i32, direct: false }];
            let rows: Vec<u32> = (0..n as u32).collect();
            let logits = harness.step(&segment, &window, &rows).unwrap();
            harness.commit(&[counted]).unwrap();
            // The window's first rows count; the model's pick behind the last of them is the
            // next token.
            let (counted, stride) = (counted as usize, logits.len() / n);
            let row = &logits[(counted - 1) * stride..][..n_vocab];
            text.truncate(at);
            text.extend(&window[..counted]);
            text.push(common::helpers::argmax(row));
            at += counted;
        }
        let window =
            reference.window(&SequenceState::new(&config), &text[..at], LogitRows::Last).unwrap();
        let rt = &window.trunk_out;
        for (cell, drafts) in &chains {
            let state = state_before(&reference, &head, (rt, wide), &text, *cell);
            let last = &rt[(cell - 1) * wide..cell * wide];
            let what = format!("{backend} after the model's steps: prompt {prompt}, cell {cell}");
            let wrongs = links_against_the_reference(
                &reference,
                &head,
                &state,
                last,
                text[*cell],
                drafts,
                None,
                &what,
            );
            eprintln!(
                "RES {what}: device {drafts:?}, {} of {LINKS} links off the reference",
                wrongs.len()
            );
            wrong.extend(wrongs);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// How far a draft of the block may fall behind the reference's most likely token, as a
/// relative error of the logits ([`common::helpers::is_near_best`]: 0.1 of the RMS of the row):
/// the block's K and V are in Q4 (`MTP_KV`), its input is the reference's residual.
const DRAFT_ERROR: f64 = 3e-2;

/// The greedy tokens the engine writes after `prompt` (a prompt of made-up words, `t5 t9 ...`),
/// with the request's drafts or without.
fn ask(runtime: &Runtime, id: u64, prompt: &[u32], max_tokens: u32, draft: bool) -> Vec<u32> {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let sink = {
        let text = text.clone();
        EventSink::new(move |event| {
            match event {
                Event::Text(piece) => text.lock().unwrap().push_str(&piece),
                Event::Done { .. } => {
                    let _ = tx.send(Ok(text.lock().unwrap().clone()));
                }
                Event::Error(error) => {
                    let _ = tx.send(Err(error.to_string()));
                }
                Event::Logprobs(_) | Event::Progress(_) | Event::Generated(_) => {}
            }
            true
        })
    };
    let words: Vec<String> = prompt.iter().map(|t| format!("t{t}")).collect();
    runtime
        .submit(
            GenerateRequest {
                lora: None,
                model: "made".into(),
                prompt: Prompt::Text(words.join(" ")),
                sampling: Sampling::default(),
                max_tokens: Some(max_tokens),
                stop: Vec::new(),
                draft,
                cache: true,
                structure: None,
                priority: 0,
                id: RequestId(id),
            },
            sink,
        )
        .unwrap();
    let text = rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap();
    text.split_whitespace().map(|w| w[1..].parse().unwrap()).collect()
}

/// Through the runtime (`dense::Dense`), the dense Qwen4 with its block on one device, split by
/// layers (whole steps and in groups of rows) and by tensors over two: the block drafts, every
/// chain it made drafts what the reference's block drafts from the reference's residuals of
/// the same text, link by link ([`links_against_the_reference`], `Dense::take_mtp_chains`: the
/// tap where the model's step left every stream, read on the block's device under each split;
/// under the tensor split among the tokens whose rows of the head are on the block's device,
/// which are all it proposes), and the greedy answer with the drafts is the answer without them or
/// parts from it only at a near tie of the reference's logits (a window's rows and a row alone
/// round apart). The prompt runs past the indexer's dense limit.
#[test]
fn the_dense_qwen4_writes_with_its_blocks_drafts_what_it_writes_without() {
    if !common::gpu::enabled() {
        return;
    }
    let model = model(7);
    let dir = std::env::temp_dir().join("ares-qwen4-dense-mtp");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("runtime.gguf");
    std::fs::write(&path, model.bytes_merged(None, true)).unwrap();
    let limit = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap().indexer.dense_limit();
    let prompt = model.shape.tokens(limit + 20, 17);
    let gguf = Gguf::open(&path).unwrap();
    let model_config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &model_config).unwrap();
    let head = MtpWeights::load(&gguf, &model_config).unwrap();
    let reference = Reference::new(&model_config, &weights).keep_residual(true);
    let mut placements = vec![("one device", Spread::Single, vec![0], 0)];
    if ares_cuda::device_count().unwrap_or(0) >= 2 {
        placements.push(("by layers", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], 0));
        placements.push(("by layers in groups", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], 8));
        placements.push(("by tensors", Spread::Tensor(vec![0.5, 0.5]), vec![0, 1], 0));
    }
    let mut wrong = Vec::new();
    for (name, spread, ordinals, pipeline_rows) in placements {
        let options = Options {
            max_rows: 64,
            logit_rows: 8,
            window_rows: 4,
            pipeline_rows,
            mtp: true,
            ..Options::default()
        };
        let dense = Dense::<Architecture>::new(
            Gguf::open(&path).unwrap(),
            common::model::byte_tokenizer(None),
            "made",
            &spread,
            options,
            1024,
        )
        .unwrap();
        let view = dense.placement().mtp().expect("the block drafts");
        // A tensor split cuts the head: the block proposes the tokens whose rows of the head are
        // on its device (`Placement::with_mtp`).
        let vocabulary: Option<Vec<u32>> =
            (view.head_rows < model_config.n_vocab as u32).then(|| match &view.head_order {
                Some(order) => order[..view.head_rows as usize].to_vec(),
                None => (0..view.head_rows).collect(),
            });
        let dense = Arc::new(dense);
        let model: Arc<dyn Model> =
            Arc::new(common::model::Wrapped::new(dense.clone()).words().cache(false));
        let mut config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: 1,
            window_rows: 4,
            warm_up: false,
            ..RuntimeConfig::default()
        };
        // The made-up model's answers repeat, which the n-gram drafter would draft alone; the
        // made-up block's drafts are seldom the model's tokens, so the engine is told to expect
        // much of them for long.
        config.ngram.min_match = 1 << 20;
        config.draft_prior = 0.95;
        let gpu = GpuConfig::new(&config, &*model);
        let devices: Vec<Device> =
            ordinals.iter().map(|d| Device::open(*d, Wait::Block).unwrap()).collect();
        let runtime = Runtime::start_gpu(model, devices, config, gpu).unwrap();
        let plain = ask(&runtime, 1, &prompt, 40, false);
        assert!(dense.take_mtp_chains().is_empty(), "{name}: no chains without drafts");
        let drafted = ask(&runtime, 2, &prompt, 40, true);
        let chains = dense.take_mtp_chains();
        let counters = runtime.snapshot().expect("the engine runs").counters;
        runtime.shutdown();
        // Every chain against the reference's from the same cells of the text written.
        let text: Vec<u32> = prompt.iter().chain(&drafted).copied().collect();
        let window =
            reference.window(&SequenceState::new(&model_config), &text, LogitRows::None).unwrap();
        let (rt, wide) = (&window.trunk_out, model_config.wide());
        let mut links = 0;
        for chain in &chains {
            // The chain's newest token is at the cell before its first draft's.
            let at = chain.position as usize - 1;
            assert_eq!(text.get(at), Some(&chain.token), "{name}: the chain's newest token");
            let state = state_before(&reference, &head, (rt, wide), &text, at);
            let last = &rt[(at - 1) * wide..at * wide];
            let what = format!("{name}: the chain at cell {at}");
            let got = &chain.drafts;
            wrong.extend(links_against_the_reference(
                &reference,
                &head,
                &state,
                last,
                chain.token,
                got,
                vocabulary.as_deref(),
                &what,
            ));
            links += got.len();
        }
        eprintln!(
            "RES dense Qwen4 with its block, {name}: {} chains of {links} links against the \
             reference's ({:?})",
            chains.len(),
            chains.iter().map(|c| (c.position, c.drafts.clone())).collect::<Vec<_>>()
        );
        assert!(links > 0, "{name}: the block's chains were watched");
        let accepted: u64 = counters.drafts_accepted_at.iter().flatten().sum();
        let tested: u64 = counters.drafts_tested_at.iter().flatten().sum();
        eprintln!(
            "RES dense Qwen4 with its block, {name}: {} links in {} steps, {accepted} of {tested} \
             drafts accepted; {} tokens in {} steps",
            counters.model_draft_links, counters.model_draft_steps, counters.tokens, counters.steps,
        );
        assert!(counters.model_draft_links > 0, "{name}: the block drafted");
        assert_eq!(plain.len(), drafted.len(), "{name}: the answers' lengths");
        if let Some(at) = plain.iter().zip(&drafted).position(|(a, b)| a != b) {
            let shared: Vec<u32> = prompt.iter().chain(&plain[..at]).copied().collect();
            let window =
                reference.window(&SequenceState::new(&model_config), &shared, LogitRows::Last);
            let window = window.unwrap();
            let logits = window.logits_of(shared.len() - 1).unwrap();
            let behind = common::helpers::behind_the_best(logits, drafted[at]);
            eprintln!(
                "TIE {name}: the answers part at token {at}: {} without drafts, {} with them, \
                 {behind:.4} of the RMS behind the reference's best",
                plain[at], drafted[at]
            );
            assert!(
                common::helpers::is_near_best(drafted[at], logits, 3e-3),
                "{name}: the drafts changed token {at} ({plain:?} against {drafted:?})"
            );
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The runtime over the dense Qwen4 at `path` with its block, placed as `spread` on `ordinals`
/// (prompts handed over in groups of `pipeline_rows` rows), one sequence of up to 16 pages, the
/// prefix cache on; the K and V of the pages from `near` on in page-locked host memory (`None`:
/// every page in VRAM).
fn start_dense(
    path: &std::path::Path,
    (spread, ordinals, pipeline_rows): (&Spread, &[u32], u32),
    near: Option<u32>,
) -> (Runtime, Arc<Dense<Architecture>>) {
    let pages = 16;
    let options = Options {
        max_rows: 64,
        logit_rows: 8,
        window_rows: 4,
        pipeline_rows,
        mtp: true,
        pool_pages: pages,
        near_pages: near,
        ..Options::default()
    };
    let dense = Arc::new(
        Dense::<Architecture>::new(
            Gguf::open(path).unwrap(),
            common::model::byte_tokenizer(None),
            "made",
            spread,
            options,
            1024,
        )
        .unwrap(),
    );
    let model: Arc<dyn Model> = Arc::new(common::model::Wrapped::new(dense.clone()).words());
    let mut config = RuntimeConfig {
        pages,
        cells_per_page: 128,
        max_slots: 1,
        window_rows: 4,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    config.ngram.min_match = 1 << 20;
    config.draft_prior = 0.95;
    let mut gpu = GpuConfig::new(&config, &*model);
    // Room for the K and V beyond VRAM next to what the executor needs.
    gpu.ram_limit += 256 << 20;
    let devices: Vec<Device> =
        ordinals.iter().map(|d| Device::open(*d, Wait::Block).unwrap()).collect();
    (Runtime::start_gpu(model, devices, config, gpu).unwrap(), dense)
}

/// K and V in RAM for the dense pipeline through the runtime (Q9 of
/// `docs/dev/architecture/pipelines.md`): the dense Qwen4 with its block, with the K and V of
/// every page but the first in page-locked host memory (the conductor makes room for them,
/// `Model::make_room`, and each step locks what its tables name, `Model::before_step`), writes
/// the greedy answer it writes with every page in VRAM, on one device and on each split over
/// two. Asked again, it reads the prompt from its prefix cache, whose second page is in RAM,
/// and writes the same; with the block's drafts (the block writes and reads its own far pool)
/// the answer is the same or parts from it only at a near tie of the reference's logits. The
/// prompt runs past the indexer's dense limit and into the second page.
#[test]
fn the_dense_qwen4_with_its_k_and_v_in_ram_writes_what_it_writes_with_them_in_vram() {
    if !common::gpu::enabled() {
        return;
    }
    let model = model(7);
    let dir = std::env::temp_dir().join("ares-qwen4-dense-mtp");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("runtime-far.gguf");
    std::fs::write(&path, model.bytes_merged(None, true)).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let limit = config.indexer.dense_limit();
    let prompt = model.shape.tokens(limit + 20, 17);
    assert!(prompt.len() > 128, "the prompt reaches the second page");
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let mut placements = vec![("one device", Spread::Single, vec![0], 0)];
    if ares_cuda::device_count().unwrap_or(0) >= 2 {
        placements.push(("by layers", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], 0));
        placements.push(("by layers in groups", Spread::Layer(vec![0.5, 0.5]), vec![0, 1], 8));
        placements.push(("by tensors", Spread::Tensor(vec![0.5, 0.5]), vec![0, 1], 0));
    }
    for (name, spread, ordinals, pipeline_rows) in placements {
        let placed = (&spread, ordinals.as_slice(), pipeline_rows);
        let (runtime, _) = start_dense(&path, placed, None);
        let vram = ask(&runtime, 1, &prompt, 40, false);
        runtime.shutdown();
        let (runtime, dense) = start_dense(&path, placed, Some(1));
        assert_eq!(
            ares_runtime::Model::far_pages(&*dense).map(|far| far.first),
            Some(1),
            "{name}: the pages from the second on are far"
        );
        let ram = ask(&runtime, 2, &prompt, 40, false);
        let again = ask(&runtime, 3, &prompt, 40, false);
        let drafted = ask(&runtime, 4, &prompt, 40, true);
        let counters = runtime.snapshot().expect("the engine runs").counters;
        runtime.shutdown();
        eprintln!(
            "RES dense Qwen4 with K and V in RAM, {name}: {} tokens as with them in VRAM: {}, \
             again from the prefix cache ({} cells reused): {}, {} links of the block",
            ram.len(),
            ram == vram,
            counters.cached_cells,
            again == vram,
            counters.model_draft_links,
        );
        assert_eq!(ram, vram, "{name}: K and V in RAM changed the answer");
        assert_eq!(again, vram, "{name}: the answer from the prefix cache");
        assert!(counters.cached_cells > 0, "{name}: the prefix cache served the prompt");
        assert_eq!(drafted.len(), vram.len(), "{name}: the answers' lengths");
        if let Some(at) = vram.iter().zip(&drafted).position(|(a, b)| a != b) {
            let shared: Vec<u32> = prompt.iter().chain(&vram[..at]).copied().collect();
            let window = reference.window(&SequenceState::new(&config), &shared, LogitRows::Last);
            let window = window.unwrap();
            let logits = window.logits_of(shared.len() - 1).unwrap();
            assert!(
                common::helpers::is_near_best(drafted[at], logits, 3e-3),
                "{name}: the drafts with K and V in RAM changed token {at} ({vram:?} against \
                 {drafted:?})"
            );
        }
    }
}
