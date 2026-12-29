//! The made-up mixtures whose feed-forward parts no file of an architecture has
//! (`ares_model::synthetic`: DeepSeek's and Mistral 5 Nano's in kind) as the runtime drives them:
//! prompts read in steps of the own scratch, on VRAM the expert slots lend, and layer by layer in
//! passes, with the misses brought from RAM and the file and with those the CPU computes, on one
//! device and split by layers. The first token of each answer is the reference's, or a near tie.
//!
//! What a session steps by hand is in `mixture_pipeline.rs`. Needs `ARES_TEST_CUDA=1` or
//! `ARES_TEST_VULKAN=1`; the split needs two devices.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_model::mixture::{HandOver, Mixture, MixtureGpu, ModelOptions, Options, Spread};
use ares_model::synthetic::{Case, made_up};
use ares_runtime::expert_store::Serve;
use ares_runtime::{GpuConfig, Model, Runtime, RuntimeConfig};
use common::gpu::{TestDevice, enabled, vulkan_enabled};
use common::helpers::{Rng, behind_the_best};
use common::model::{Wrapped, byte_tokenizer, submit_words};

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
    let cases = made_up("qwen4exp").into_iter().filter(|case| !case.is_its_file());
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
