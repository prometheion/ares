//! The made-up mixtures whose feed-forward parts no file of an architecture has
//! (`ares_model::synthetic`: DeepSeek's and Mistral 5 Nano's in kind) as the runtime drives them:
//! prompts read in steps of the own scratch, on VRAM the expert slots lend, and layer by layer in
//! passes, with the misses brought from RAM and the file and with those the CPU computes, on one
//! device and split by layers. The first token of each answer is the reference's, or a near tie.
//! And a prompt that comes twice, whose second answer starts from a checkpoint of the prompt cache.
//!
//! What a session steps by hand is in `mixture_pipeline.rs`. Needs `ARES_TEST_CUDA=1` or
//! `ARES_TEST_VULKAN=1`; the split needs two devices.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ares_api::{LogprobRequest, Sampling, TokenProbs};
use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_model::mixture::{HandOver, Mixture, MixtureGpu, ModelOptions, Options, Spread};
use ares_model::synthetic::{Case, made_up};
use ares_runtime::expert_store::Serve;
use ares_runtime::{GpuConfig, Model, Runtime, RuntimeConfig};
use common::gpu::{TestDevice, enabled, vulkan_enabled};
use common::helpers::{Rng, behind_the_best};
use common::model::{Wrapped, byte_tokenizer, submit_sampled, submit_words};

mod common;

const CELLS: u32 = 1024;
const PAGES: u32 = 16;

/// How a prompt is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    /// In steps of 32 rows, on the parts' own scratch.
    Steps,
    /// In steps of up to 128 rows, on VRAM the expert slots lend.
    Lent,
    /// Layer by layer, in micro-batches of 32 rows.
    Pass,
}

/// The described mixtures, their files written.
fn described() -> Vec<(Case, PathBuf)> {
    let changed = made_up("qwen4exp").into_iter().filter(|case| !case.is_its_file());
    let cases = changed.chain(made_up("nemochonk")).filter(|case| !case.by_layers_alone);
    let written = cases.enumerate().map(|(at, case)| {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("described-{at}.gguf"));
        std::fs::write(&path, &case.file).expect("the test directory is writable");
        (case, path)
    });
    written.collect()
}

/// The answer of `n` tokens to `prompt` of the model of `case` on `devices`, and what its wide
/// steps found.
fn answer<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>(
    (case, path): &(Case, PathBuf),
    devices: Vec<D>,
    read: Read,
    serve: Serve,
    prompt: &[u32],
    n: u32,
) -> (Vec<u32>, ares_model::mixture::WideStats, u64) {
    let gguf = Gguf::open(path).unwrap();
    let (shape, tensors) = case.describe(&gguf);
    let experts: u64 = tensors
        .layers
        .iter()
        .filter_map(|layer| layer.ffn.routed())
        .map(|moe| moe.n_expert() as u64 * moe.expert_bytes())
        .sum();
    let (own, max_rows) = (32, if read == Read::Lent { 128 } else { 32 });
    let opts = ModelOptions {
        part: Options {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows,
            own_rows: own,
            logit_rows: 8,
            window_rows: 8,
            max_slots: 2,
            cells: CELLS,
            pool_pages: PAGES,
            ..Options::default()
        },
        headroom: 512 << 20,
        spread: Spread::Layers,
        bounds: (devices.len() > 1).then(|| vec![0, shape.n_layer() / 2, shape.n_layer()]),
        reserve: Some(0),
        cpu_workers: Some(2),
        pass_rows: if read == Read::Pass { CELLS } else { 0 },
        hand_over: HandOver::Groups,
        serve,
        // The CPU gets a layer's misses from RAM: with slots for some half of a device's experts
        // there are such after a first prompt. The other prompts find no slot filled.
        slot_bytes: (serve == Serve::Cpu).then(|| experts / 2 / devices.len() as u64),
        ..ModelOptions::default()
    };
    let row = case.architecture(&gguf);
    let model =
        Mixture::described(row, gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    let model = Arc::new(model);
    let config =
        RuntimeConfig { pages: PAGES, cells_per_page: 128, max_slots: 2, ..Default::default() };
    let wrapped: Arc<dyn Model> = Arc::new(Wrapped::new(model.clone()).words().cache(false));
    let mut gpu = GpuConfig::new(&config, &*wrapped);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("the runtime starts");
    let warm: Vec<u32> = prompt.iter().rev().copied().collect();
    let ask = |id, prompt: &[u32], n| {
        let answer = submit_words(&runtime, id, prompt, n);
        answer.recv_timeout(Duration::from_secs(120)).expect("an answer in time").unwrap().tokens
    };
    if serve == Serve::Cpu {
        ask(1, &warm, 1);
    }
    let answer = ask(2, prompt, n);
    let wide = model.wide_stats().expect("the parts are open");
    let loans = model.take_store_stats().expect("the parts are open").scratch_loans;
    runtime.shutdown();
    (answer, wide, loans)
}

/// On a model with layers without experts, a pass on a split by layers records each part's
/// stages under its layers with experts: the first pass read whole measures every one, and
/// the next pass of several groups is decided by those numbers and handed over in groups.
#[test]
fn a_pass_on_a_split_records_stages_by_layers_with_experts() {
    if enabled() {
        measured_pass::<ares_cuda::Device>();
    }
    if vulkan_enabled() {
        measured_pass::<ares_vulkan::Device>();
    }
}

fn measured_pass<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>() {
    if D::count() < 2 {
        eprintln!("skipped: two devices for the split by layers");
        return;
    }
    let (case, path) = described()
        .into_iter()
        .find(|(case, path)| {
            let gguf = Gguf::open(path).unwrap();
            let (shape, _) = case.describe(&gguf);
            shape.n_moe() < shape.n_layer()
        })
        .expect("a described model with layers without experts");
    let gguf = Gguf::open(&path).unwrap();
    let (shape, _) = case.describe(&gguf);
    let prompt = |seed| {
        let mut rng = Rng(seed);
        (0..700).map(|_| rng.below(shape.n_vocab as u64) as u32).collect::<Vec<_>>()
    };
    let (first_prompt, next_prompt, third_prompt) = (prompt(31), prompt(37), prompt(41));
    let devices: Vec<D> = (0..2).map(<D as TestDevice>::open).collect();
    let context = 1024;
    let opts = ModelOptions {
        part: Options {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows: 32,
            own_rows: 32,
            logit_rows: 8,
            window_rows: 8,
            max_slots: 2,
            cells: context,
            pool_pages: PAGES,
            ..Options::default()
        },
        headroom: 512 << 20,
        spread: Spread::Layers,
        bounds: Some(vec![0, shape.n_layer() / 2, shape.n_layer()]),
        reserve: Some(0),
        cpu_workers: Some(2),
        pass_rows: context,
        hand_over: HandOver::Measured,
        serve: Serve::Stream,
        ..ModelOptions::default()
    };
    let row = case.architecture(&gguf);
    let model =
        Mixture::described(row, gguf, byte_tokenizer(None), "made", &devices, opts, context)
            .unwrap();
    let model = Arc::new(model);
    let config =
        RuntimeConfig { pages: PAGES, cells_per_page: 128, max_slots: 2, ..Default::default() };
    let wrapped: Arc<dyn Model> = Arc::new(Wrapped::new(model.clone()).words().cache(false));
    let mut gpu = GpuConfig::new(&config, &*wrapped);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("the runtime starts");
    let ask = |id, prompt: &[u32], n| {
        let answer = submit_words(&runtime, id, prompt, n);
        answer.recv_timeout(Duration::from_secs(120)).expect("an answer in time").unwrap().tokens
    };
    let _ = ask(1, &first_prompt, 4);
    let stages = model.pass_stage_costs().expect("the parts are open");
    let first_choice = model.pass_hand_over().expect("a pass of several groups chose");
    let what = format!("{}, 2 devices", case.name);
    eprintln!("STAGES {what}: {stages:?}, first choice {first_choice:?}");
    assert!(
        stages.iter().all(|stage| stage.own.is_some() && stage.whole_wait.is_some()),
        "{what}: stages {stages:?}"
    );
    assert!(
        !first_choice.0 && first_choice.1.contains("has not run a pass read whole yet"),
        "{what}: {first_choice:?}"
    );
    let _ = ask(2, &next_prompt, 4);
    let (groups, why) = model.pass_hand_over().expect("a pass of several groups chose");
    eprintln!("STAGES {what}: second choice groups {groups}: {why}");
    assert!(
        why.contains("device 0") && why.contains("wait"),
        "{what}: the second pass is decided by the parts' numbers: {why}"
    );
    let _ = ask(3, &third_prompt, 4);
    let (groups, why) = model.pass_hand_over().expect("a pass of several groups chose");
    runtime.shutdown();
    eprintln!("STAGES {what}: third choice groups {groups}: {why}");
    // Whether the measured numbers choose groups depends on the device's speed in this run;
    // what the test holds is that the choice is still made from those numbers, not from a
    // stage that never recorded.
    assert!(
        why.contains("device 0") && why.contains("wait"),
        "{what}: the third pass is decided by the parts' numbers: {why}"
    );
}

fn prompts_are_read<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>() {
    let mut rng = Rng(23);
    for model in &described() {
        let gguf = Gguf::open(&model.1).unwrap();
        let (shape, _) = model.0.describe(&gguf);
        let prompt: Vec<u32> = (0..640).map(|_| rng.below(shape.n_vocab as u64) as u32).collect();
        let trace = model.0.trace(&gguf, &prompt);
        let want = trace.logits.last().unwrap();
        for parts in 1..=D::count().min(2) {
            for (read, serve) in [
                (Read::Steps, Serve::Stream),
                (Read::Lent, Serve::Stream),
                (Read::Pass, Serve::Stream),
                (Read::Pass, Serve::Cpu),
            ] {
                let devices = (0..parts).map(|d| D::open(d)).collect();
                let (got, wide, loans) = answer::<D>(model, devices, read, serve, &prompt, 2);
                let behind = behind_the_best(want, got[0]);
                let what = format!("{}, {parts} device(s), {read:?}, {serve:?}", model.0.name);
                eprintln!(
                    "RES {what}: the first token is {behind:.3} of the RMS behind the \
                     reference's; {} experts missed in {} layers, {} on the CPU, {loans} loans",
                    wide.missing, wide.layers, wide.cpu_experts
                );
                assert!(behind < 0.13, "{what}: {behind}");
                assert!(wide.layers > 0 && wide.missing > 0, "{what}: {wide:?}");
                assert_eq!(loans > 0, read != Read::Steps, "{what}: {loans} loans");
                assert_eq!(wide.cpu_experts > 0, serve == Serve::Cpu, "{what}: {wide:?}");
            }
        }
    }
}

#[test]
fn prompts_of_described_mixtures_start_as_the_reference() {
    if enabled() {
        prompts_are_read::<ares_cuda::Device>();
    }
}

#[test]
fn prompts_of_described_mixtures_start_as_the_reference_on_vulkan() {
    if vulkan_enabled() {
        prompts_are_read::<ares_vulkan::Device>();
    }
}

/// A layer whose routers run in front of its mixers has its experts computed beside them. With every
/// expert in a slot they are done before the last micro-batch is enqueued, and that one still
/// writes its rows of the layer's output: the experts' sums go in behind it. Until 2026-12-30 they went
/// in as soon as they were there, and the later rows had none of them: a wrong first token,
/// 0.7 to 1.5 of the RMS from the same prompt in steps, and wrong keys and values behind it.
fn passes_with_every_expert_in_vram<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>() {
    for (case, path) in &described() {
        let gguf = Gguf::open(path).unwrap();
        let shape = case.describe(&gguf).0;
        let prompts: Vec<Vec<u32>> = (1..=6)
            .map(|seed| {
                let mut rng = Rng(seed);
                (0..640).map(|_| rng.below(shape.n_vocab as u64) as u32).collect()
            })
            .collect();
        let read = |pass_rows: u32| -> Vec<TokenProbs> {
            let gguf = Gguf::open(path).unwrap();
            let opts = ModelOptions {
                part: Options {
                    kv: (CacheFormat::Q8, CacheFormat::Q8),
                    max_rows: 32,
                    own_rows: 32,
                    logit_rows: 8,
                    window_rows: 8,
                    max_slots: 2,
                    cells: CELLS,
                    pool_pages: PAGES,
                    ..Options::default()
                },
                headroom: 512 << 20,
                spread: Spread::Layers,
                reserve: Some(0),
                cpu_workers: Some(2),
                pass_rows,
                serve: Serve::Stream,
                ..ModelOptions::default()
            };
            let devices = vec![D::open(0)];
            let row = case.architecture(&gguf);
            let words = byte_tokenizer(None);
            let model =
                Mixture::described(row, gguf, words, "made", &devices, opts, CELLS).unwrap();
            let model = Arc::new(model);
            let config = RuntimeConfig {
                pages: PAGES,
                cells_per_page: 128,
                max_slots: 2,
                ..Default::default()
            };
            let wrapped: Arc<dyn Model> =
                Arc::new(Wrapped::new(model.clone()).words().cache(false));
            let mut gpu = GpuConfig::new(&config, &*wrapped);
            gpu.ram_limit += 256 << 20;
            gpu.vram_headroom = 512 << 20;
            let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("it starts");
            let all = shape.experts().count as u32;
            model.fill(&mut |_| (0..all).collect()).expect("open").expect("the tiers fill");
            let first = |(id, prompt): (usize, &Vec<u32>)| {
                let greedy = Sampling {
                    temperature: Some(0.0),
                    logprobs: Some(LogprobRequest { top: 20, after_chain: false }),
                    ..Sampling::default()
                };
                let answer = submit_sampled(&runtime, id as u64 + 1, prompt, 1, greedy);
                let answer = answer.recv_timeout(Duration::from_secs(120)).expect("in time");
                answer.unwrap().probs[0].clone()
            };
            let answers = prompts.iter().enumerate().map(first).collect();
            runtime.shutdown();
            answers
        };
        let (steps, pass) = (read(0), read(CELLS));
        let off: Vec<f64> = pass.iter().zip(&steps).map(|(a, b)| apart(a, b)).collect();
        eprintln!("RES {}, every expert in VRAM: passes are {off:.3?} from steps", case.name);
        assert!(off.iter().all(|off| *off < 0.05), "{}: {off:.3?}", case.name);
    }
}

#[test]
fn a_pass_with_every_expert_in_vram_answers_as_steps_do() {
    if enabled() {
        passes_with_every_expert_in_vram::<ares_cuda::Device>();
    }
    if vulkan_enabled() {
        passes_with_every_expert_in_vram::<ares_vulkan::Device>();
    }
}

/// How far the second answer to each of `prompts`, which come twice in a row, starts from the first,
/// of the model of `case` with its prompt cache ([`apart`]), and the least of a second prompt that
/// the cache held.
fn twice<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>(
    (case, path): &(Case, PathBuf),
    devices: Vec<D>,
    prompts: &[Vec<u32>],
) -> (Vec<f64>, u32) {
    let gguf = Gguf::open(path).unwrap();
    let shape = case.describe(&gguf).0;
    let n_layer = shape.n_layer();
    let opts = ModelOptions {
        part: Options {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows: 32,
            logit_rows: 8,
            window_rows: 8,
            max_slots: 2,
            cells: CELLS,
            pool_pages: PAGES,
            ..Options::default()
        },
        headroom: 512 << 20,
        spread: Spread::Layers,
        bounds: (devices.len() > 1).then(|| vec![0, n_layer / 2, n_layer]),
        reserve: Some(0),
        cpu_workers: Some(2),
        ..ModelOptions::default()
    };
    let row = case.architecture(&gguf);
    let model =
        Mixture::described(row, gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    let model = Arc::new(model);
    let checkpoint = model.prefix_cache().expect("a mixture keeps prompts").bytes();
    let config = RuntimeConfig {
        pages: PAGES,
        cells_per_page: 128,
        max_slots: 2,
        checkpoint_prompt_interval: 128,
        checkpoint_generation_interval: 128,
        cache_ram: 8 * checkpoint,
        ..Default::default()
    };
    let wrapped: Arc<dyn Model> = Arc::new(Wrapped::new(model.clone()).words());
    let mut gpu = GpuConfig::new(&config, &*wrapped);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("the runtime starts");
    // Every expert in a slot, so that none is left to the CPU, whose arithmetic is another.
    let all = shape.experts().count as u32;
    model.fill(&mut |_| (0..all).collect()).expect("the parts are open").expect("the tiers fill");
    let ask = |id, prompt: &[u32]| {
        let probabilities = Some(LogprobRequest { top: 20, after_chain: false });
        let greedy =
            Sampling { temperature: Some(0.0), logprobs: probabilities, ..Sampling::default() };
        let answer = submit_sampled(&runtime, id, prompt, 1, greedy);
        answer.recv_timeout(Duration::from_secs(120)).expect("an answer in time").unwrap()
    };
    let mut held = u32::MAX;
    let answers = (1..).step_by(2).zip(prompts).map(|(id, prompt)| {
        let (first, second) = (ask(id, prompt), ask(id + 1, prompt));
        assert_eq!(first.usage.cached_prompt_tokens, 0, "a prompt that is new");
        held = held.min(second.usage.cached_prompt_tokens);
        apart(&first.probs[0], &second.probs[0])
    });
    let answers = answers.collect();
    let restored = runtime.snapshot().expect("the engine runs").counters.checkpoints_restored;
    assert_eq!(restored, prompts.len() as u64, "each second prompt resumes from a checkpoint");
    runtime.shutdown();
    (answers, held)
}

/// The RMS between two rows' logarithms of the probabilities of the tokens that both have among their
/// most likely ones.
fn apart(a: &TokenProbs, b: &TokenProbs) -> f64 {
    let of = |token| b.alternatives.iter().find(|other| other.token == token);
    let both = a.alternatives.iter().filter_map(|one| Some((one.logprob, of(one.token)?.logprob)));
    let off: Vec<f64> = both.map(|(a, b)| f64::from(a - b).powi(2)).collect();
    (off.iter().sum::<f64>() / off.len() as f64).sqrt()
}

/// The state of recurrent layers that update it more than once a row goes to the prompt cache and
/// comes back. (The other mixtures here have Qwen4's recurrent layers, which `qwen4exp_prefix.rs`
/// holds to the same answers.)
///
/// The second answer's first token comes straight from the restored state, and its row was read in
/// another step than the first one's. Of twelve prompts the one in the middle is 0.005 to 0.007 off
/// on an RTX 4070, an RTX 3060 and an RTX 5060 Ti, on CUDA and on Vulkan, and 0.5 to 0.9 with half of the
/// state left behind. A row that picks another expert at a near tie is as far off as that, so no row
/// says it alone, nor do the tokens (measured 2026-12-29).
fn prompts_resume<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>() {
    let mut tested = 0;
    for model in &described() {
        let shape = model.0.describe(&Gguf::open(&model.1).unwrap()).0;
        if shape.recurrent.updates == 1 {
            continue;
        }
        tested += 1;
        let prompt = |seed| {
            let mut rng = Rng(seed);
            (0..300).map(|_| rng.below(shape.n_vocab as u64) as u32).collect()
        };
        let prompts: Vec<Vec<u32>> = (1..=12).map(prompt).collect();
        for parts in 1..=D::count().min(2) {
            let devices = (0..parts).map(|d| D::open(d)).collect();
            let (mut off, held) = twice::<D>(model, devices, &prompts);
            off.sort_by(f64::total_cmp);
            let median = off[off.len() / 2];
            let what = format!("{}, {parts} device(s)", model.0.name);
            eprintln!("RES {what}: {held} of 300 tokens from the cache, the rows {off:.3?} off");
            assert!(held >= 256, "{what}: {held} tokens from the cache");
            assert!(median < 0.05, "{what}: the row in the middle is {median:.3} off");
        }
    }
    assert!(tested > 0, "no described mixture has such layers");
}

#[test]
fn a_prompt_of_a_described_mixture_resumes_from_the_cache() {
    if enabled() {
        prompts_resume::<ares_cuda::Device>();
    }
}

#[test]
fn a_prompt_of_a_described_mixture_resumes_from_the_cache_on_vulkan() {
    if vulkan_enabled() {
        prompts_resume::<ares_vulkan::Device>();
    }
}

/// What the plan of a mixture books on each device is what its part reserves there when it opens, kind
/// by kind: weights, the state of the sequences, K and V with the indexer's keys, and a step's
/// buffers. A plan that books less takes the difference from the expert slots at the load; one that
/// books more leaves VRAM empty.
fn plans_book_what_the_parts_take<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>() {
    let mut tested = 0;
    for case in made_up("qwen4exp").into_iter().chain(made_up("nemochonk")) {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("planned.gguf");
        std::fs::write(&path, &case.file).expect("the test directory is writable");
        let gguf = Gguf::open(&path).unwrap();
        let shape = case.describe(&gguf).0;
        if !case.is_its_file() || !shape.has_experts() {
            continue;
        }
        for parts in 1..=D::count().min(2) {
            tested += 1;
            let devices: Vec<D> = (0..parts).map(|d| D::open(d)).collect();
            let opts = ModelOptions {
                part: Options {
                    kv: (CacheFormat::Q8, CacheFormat::Q8),
                    max_rows: 32,
                    logit_rows: 8,
                    window_rows: 8,
                    max_slots: 2,
                    cells: CELLS,
                    pool_pages: PAGES,
                    ..Options::default()
                },
                headroom: 512 << 20,
                spread: Spread::Layers,
                bounds: (parts > 1).then(|| vec![0, shape.n_layer() / 2, shape.n_layer()]),
                reserve: Some(0),
                cpu_workers: Some(2),
                ..ModelOptions::default()
            };
            let (placement, _) =
                ares_model::mixture::place::<D::Gpu>(&gguf, &devices, &opts).unwrap();
            let gguf = Gguf::open(&path).unwrap();
            let tokenizer = byte_tokenizer(None);
            let model = Mixture::new(gguf, tokenizer, "made", &devices, opts, CELLS).unwrap();
            let model = Arc::new(model);
            let config = RuntimeConfig {
                pages: PAGES,
                cells_per_page: 128,
                max_slots: 2,
                ..Default::default()
            };
            let wrapped: Arc<dyn Model> = Arc::new(Wrapped::new(model.clone()).cache(false));
            let mut gpu = GpuConfig::new(&config, &*wrapped);
            gpu.ram_limit += 256 << 20;
            gpu.vram_headroom = 512 << 20;
            let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("it starts");
            for (plan, report) in placement.devices.iter().zip(model.reports()) {
                let what = format!("{}, device {} of {parts}", case.name, report.index);
                let pages = report.ledger.iter().find(|(name, _)| name == "state pages");
                assert_eq!(plan.weights, report.weights, "{what}: the weights");
                assert_eq!(plan.state, 2 * report.state_per_slot, "{what}: the state");
                assert_eq!(Some(plan.pools), pages.map(|(_, bytes)| *bytes), "{what}: the pools");
                // A device behind the first gets the residual of 32 rows, one step's and the next's.
                let inbox = if report.index > 0 { 2 * 32 * 4 * shape.wide() as u64 } else { 0 };
                assert_eq!(plan.step, report.scratch + inbox, "{what}: a step's buffers");
                assert_eq!(report.slots, plan.experts, "{what}: a slot for every expert");
            }
            runtime.shutdown();
        }
    }
    assert!(tested > 0, "no made-up mixture is the file of its architecture");
}

#[test]
fn a_plan_books_what_the_parts_take() {
    if enabled() {
        plans_book_what_the_parts_take::<ares_cuda::Device>();
    }
    if vulkan_enabled() {
        plans_book_what_the_parts_take::<ares_vulkan::Device>();
    }
}
