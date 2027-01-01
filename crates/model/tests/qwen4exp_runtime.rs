//! `qwen4exp` as the runtime drives it: a made-up model of the architecture
//! on the GPUs, through the device threads, the step record, the page tables
//! of the conductor and the expert store, against the model's own session.
//!
//! The tests open GPUs and are skipped unless `ARES_TEST_CUDA=1` is set; the
//! placements over two devices need two. The twins on Vulkan (`_on_vulkan`)
//! run on one device with `ARES_TEST_VULKAN=1` (`ARES_TEST_DEVICE` names it).
//! Every placement is run: the layers
//! on one device, a range of layers on each of two, and both devices on every
//! layer. The model's vocabulary is a placeholder, so the tests give prompts
//! as the text `t5 t9 ...` and read the answers back the same way. `ARES_TEST_DEVICES` (two or
//! more numbers, `0,1,0` for three parts on two cards) names the cards of the split by layers.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use ares_api::{
    BiasKey, ChatFormat, Engine, EngineError, Event, EventSink, GenerateRequest, Json, LogitBias,
    LogprobRequest, LoraSelection, Prompt, RequestId, Sampling, TokenProbs,
};
use ares_core::GgmlType;
use ares_cuda::{CacheFormat, Device, Wait, device_count};
use ares_gguf::{Gguf, GgufBuilder};
use ares_gpu::GpuDevice;
use ares_model::lora::LoraSet;
use ares_model::mixture::{
    DflashFused, Mixture, MixtureGpu, ModelOptions, MtpDrafted, Options, Rows, Session,
    SessionOptions, Spread, Wanted, WorkerLag,
};
use ares_model::mixture::{HandOver, StageReport};
use ares_model::qwen4exp::reference::Observer;
use ares_model::qwen4exp::synthetic::{Shape, Synthetic};
use ares_model::qwen4exp::{
    Config, Inputs, LogitRows, MtpState, MtpWeights, Reference, RoundedPart, SequenceState, Weights,
};
use ares_runtime::expert_store::Serve;
use ares_runtime::testing::FaultWatch;
use ares_runtime::{
    DeviceModel, DeviceTransfer, DrafterKind, EncodedPrompt, GpuConfig, GraphCounts, ImageInput,
    ImageSpan, Logits, Machine, Model, ModelDrafts, ModelError, Pick, RecordView, Rule, Runtime,
    RuntimeConfig, SequenceFault, Spans, StepContext, TowerJob, TransferContext, Vision,
};
use ares_tokenizer::ChatOptions;
use common::gpu::enabled;
use common::helpers::{behind_the_best, is_near_best, selection_near_ties};
use common::mixture::{open as open_mixture, pages_are_planned};
use common::model::{Wrapped, byte_tokenizer, words};

mod common;

const MAX_ROWS: u32 = 8;
/// The rows of a step that reads a slice of a prompt on the many-row kernels.
const WIDE_ROWS: u32 = 64;
const CELLS: u32 = 512;
const SLOTS: u32 = 2;

/// The made-up mixture of the tests.
fn model(seed: u64) -> Synthetic {
    Synthetic::small_kernels(seed)
}

fn gguf_path(seed: u64) -> PathBuf {
    gguf_path_of(seed, GgmlType::IQ2_S, GgmlType::Q2_0)
}

/// The file of the made-up model with gate and up of the experts as `gate_ty` and down as
/// `down_ty` (an inner width of 64, or of the type's block where that is larger).
fn gguf_path_of(seed: u64, gate_ty: GgmlType, down_ty: GgmlType) -> PathBuf {
    let mut synthetic = model(seed);
    synthetic.shape.expert_ff = (down_ty.block_values() as usize).max(64);
    let name = if (gate_ty, down_ty) == (GgmlType::IQ2_S, GgmlType::Q2_0) {
        format!("q4rt-{seed}.gguf")
    } else {
        format!("q4rt-{seed}-{gate_ty}-{down_ty}.gguf")
    };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, synthetic.bytes_with_experts(gate_ty, down_ty))
        .expect("the test directory is writable");
    path
}

/// How the model is spread over the devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    /// Every layer on the one device.
    One,
    /// A range of layers on each of two devices.
    Layers,
    /// Both devices on every layer.
    Shared,
}

fn placements() -> Vec<Placement> {
    let mut all = vec![Placement::One];
    if device_count().expect("the CUDA driver") >= 2 {
        all.push(Placement::Layers);
        // The kernels of two devices on every layer wait in a step for the host, which a step
        // split at the experts must not (`ARES_TEST_SPLIT_EXPERTS`, `common::gpu::enabled`).
        if std::env::var_os("ARES_TEST_SPLIT_EXPERTS").is_none() {
            all.push(Placement::Shared);
        }
    }
    all
}

/// The cards a split by layers runs on: the ones `ARES_TEST_DEVICES` names when it names two or
/// more (`0,1,0` for three parts on two cards, one of them twice), else `0,1`.
fn layer_cards() -> Vec<u32> {
    let named: Vec<u32> = std::env::var("ARES_TEST_DEVICES")
        .unwrap_or_default()
        .split(',')
        .filter(|d| !d.trim().is_empty())
        .map(|d| d.trim().parse().expect("ARES_TEST_DEVICES: a list of numbers"))
        .collect();
    if named.len() >= 2 { named } else { vec![0, 1] }
}

fn open_devices(placement: Placement) -> Vec<Device> {
    let cards = match placement {
        Placement::One => vec![0],
        Placement::Layers => layer_cards(),
        Placement::Shared => vec![0, 1],
    };
    cards.into_iter().map(|d| Device::open(d, Wait::Spin).expect("open device")).collect()
}

thread_local! {
    /// How the passes of the models this test thread opens are handed over from device to device
    /// ([`handing_as`]).
    static HANDING: std::cell::Cell<HandOver> = const { std::cell::Cell::new(HandOver::Groups) };
    /// Whether the worker of the models this test thread opens on two devices that share every layer
    /// holds experts only ([`with_worker_of_experts`]).
    static EXPERTS_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets how the passes of the models this thread opens are handed over until the guard drops: the
/// tests of a pass on a split by layers run in groups and read whole.
fn handing_as(handing: HandOver) -> impl Drop {
    struct Restore(HandOver);
    impl Drop for Restore {
        fn drop(&mut self) {
            HANDING.set(self.0);
        }
    }
    Restore(HANDING.replace(handing))
}

/// Sets until the guard drops whether the worker of the models this thread opens holds experts only
/// (`core_share` 1, the shared expert on the mixer), as the trial at load keeps it on the two
/// development cards, or half of the recurrent heads and the shared expert too.
fn with_worker_of_experts(only: bool) -> impl Drop {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            EXPERTS_ONLY.set(self.0);
        }
    }
    Restore(EXPERTS_ONLY.replace(only))
}

fn options(
    placement: Placement,
    n_layer: usize,
    pages: u32,
    window_rows: u32,
    rows: u32,
) -> ModelOptions {
    ModelOptions {
        part: Options {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows: rows,
            logit_rows: MAX_ROWS,
            window_rows,
            max_slots: SLOTS,
            cells: CELLS,
            pool_pages: pages,
            ..Options::default()
        },
        // The tests share the cards with whatever else runs.
        headroom: 512 << 20,
        spread: match placement {
            Placement::Shared => Spread::Tensor {
                mixer: Some(0),
                core_share: Some(if EXPERTS_ONLY.get() { 1.0 } else { 0.5 }),
                shared_on_mixer: Some(EXPERTS_ONLY.get()),
                worker_shares: None,
            },
            _ => Spread::Layers,
        },
        bounds: (placement == Placement::Layers).then(|| {
            let parts = layer_cards().len();
            (0..=parts).map(|p| p * n_layer / parts).collect()
        }),
        // Every expert has a slot: none is to be evicted between steps.
        reserve: Some(0),
        cpu_workers: Some(2),
        // The tests of a pass are of the pass in groups unless they say otherwise
        // ([`handing_as`]): the choice of the hand-over would not take it for the first pass of
        // a model. The tests of the choice itself ask for it ([`start_serving_handing`]).
        hand_over: HANDING.get(),
        ..ModelOptions::default()
    }
}

/// The model of the runtime with the made-up words (a prompt is `t5 t9 ...`, a token
/// prints as `t5 `), with its prefix cache or without.
fn made<B: MixtureGpu>(inner: &Arc<Mixture<B>>, cache: Cache) -> Wrapped {
    Wrapped::new(inner.clone()).words().cache(cache == Cache::On)
}

/// Whether the engine over [`made`] has the model's prefix cache.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cache {
    On,
    Off,
}

/// The runtime over the made-up model on `placement`, with `pages` pages of
/// 128 cells in the pool.
fn start(
    seed: u64,
    placement: Placement,
    pages: u32,
    config: RuntimeConfig,
) -> (Runtime, Arc<Mixture>) {
    start_rows(seed, placement, pages, config, MAX_ROWS)
}

/// [`start`] with steps of up to `rows` rows.
fn start_rows(
    seed: u64,
    placement: Placement,
    pages: u32,
    config: RuntimeConfig,
    rows: u32,
) -> (Runtime, Arc<Mixture>) {
    start_at(&gguf_path(seed), placement, pages, config, rows)
}

/// [`start`] for the model file at `path`, an engine whose tier of experts in RAM follows
/// `machine`, in pieces of `piece` bytes.
fn start_following(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    machine: &Arc<Machine>,
    piece: usize,
    cache_ram: u64,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, MAX_ROWS);
    opts.ram_piece = Some(piece);
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config = RuntimeConfig {
        pages,
        cells_per_page: 128,
        max_slots: SLOTS,
        cache_ram,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu_following(model, devices, config, gpu, Some(machine.clone()))
        .expect("the runtime starts");
    (runtime, inner)
}

/// The bytes of memory of its own that this process has, as the kernel counts them, page-locked or
/// not: in RAM or in swap. A machine short of memory moves pages from the one to the other as it
/// likes, those of page-locked memory in the books alone, so what is in RAM says nothing alone;
/// neither do the pages of mapped files, which it drops and reads again.
fn own_memory() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let field = |name: &str| {
        let line = status.lines().find_map(|line| line.strip_prefix(name));
        let kib = line.and_then(|line| line.trim().strip_suffix("kB"));
        let kib = kib.unwrap_or_else(|| panic!("no {name} in /proc/self/status"));
        kib.trim().parse::<u64>().unwrap() * 1024
    };
    field("RssAnon:") + field("RssShmem:") + field("VmSwap:")
}

/// [`start_rows`] for the model file at `path`.
fn start_at(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    config: RuntimeConfig,
    rows: u32,
) -> (Runtime, Arc<Mixture>) {
    start_with(path, None, placement, pages, config, rows, Cache::On)
}

/// The file of a made-up MTP block for the made-up model of `seed`, its
/// experts in the types of the model's.
fn draft_path(seed: u64) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4rt-{seed}-draft.gguf"));
    std::fs::write(&path, model(seed).draft_bytes(Some((GgmlType::IQ2_S, GgmlType::Q2_0))))
        .expect("the test directory is writable");
    path
}

/// [`start`] for a model that drafts with its MTP block: windows of up to
/// eight rows.
fn start_drafting(seed: u64, placement: Placement, pages: u32) -> (Runtime, Arc<Mixture>) {
    let config = RuntimeConfig { window_rows: 8, ..RuntimeConfig::default() };
    start_with(
        &gguf_path(seed),
        Some(&draft_path(seed)),
        placement,
        pages,
        config,
        MAX_ROWS,
        Cache::On,
    )
}

/// [`start_drafting`] without the prices the conductor measures at the
/// start: windows are then chosen by what they are expected to bring alone,
/// so that a block whose drafts are never right goes on drafting whatever a
/// link costs on the day.
fn start_drafting_unpriced(seed: u64, placement: Placement, pages: u32) -> (Runtime, Arc<Mixture>) {
    start_drafting_unpriced_rows(seed, placement, pages, MAX_ROWS)
}

/// [`start_drafting_unpriced`] with steps of up to `rows` rows.
fn start_drafting_unpriced_rows(
    seed: u64,
    placement: Placement,
    pages: u32,
    rows: u32,
) -> (Runtime, Arc<Mixture>) {
    let config = RuntimeConfig { window_rows: 8, warm_up: false, ..RuntimeConfig::default() };
    start_with(&gguf_path(seed), Some(&draft_path(seed)), placement, pages, config, rows, Cache::On)
}

/// [`start_at`], with the MTP block of the file `draft` when there is one.
fn start_with(
    path: &std::path::Path,
    draft: Option<&std::path::Path>,
    placement: Placement,
    pages: u32,
    config: RuntimeConfig,
    rows: u32,
    cache: Cache,
) -> (Runtime, Arc<Mixture>) {
    start_on(open_devices(placement), path, draft, placement, pages, config, rows, cache)
}

/// [`start_with`] on `devices` of any backend, the ones `placement` names.
#[allow(clippy::too_many_arguments)]
fn start_on<D: GpuDevice>(
    devices: Vec<D>,
    path: &std::path::Path,
    draft: Option<&std::path::Path>,
    placement: Placement,
    pages: u32,
    config: RuntimeConfig,
    rows: u32,
    cache: Cache,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(placement, n_layer, pages, MAX_ROWS, rows);
    let inner = open_mixture(gguf, draft, &devices, opts, CELLS);
    let inner = Arc::new(inner);
    let config = RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..config };
    let model: Arc<dyn Model> = Arc::new(made(&inner, cache));
    let mut gpu = GpuConfig::new(&config, &*model);
    // Room for the tier of experts next to what the executor needs.
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    (runtime, inner)
}

/// The bytes of a block the plan does not count would be missing from the expert slots, the near
/// pages and the widest step, so a model does not take it.
#[test]
fn a_block_that_the_plan_does_not_count_is_refused() {
    if !enabled() {
        return;
    }
    let devices = open_devices(Placement::One);
    let gguf = Gguf::open(gguf_path(1)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(Placement::One, n_layer, 16, MAX_ROWS, MAX_ROWS);
    let model = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    let Err(refused) = model.with_mtp(Gguf::open(draft_path(1)).unwrap()) else {
        panic!("the model took a block that its plan does not count");
    };
    assert!(refused.to_string().contains("does not count"), "{refused}");
}

/// [`start_drafting`] on two devices that share every layer, the second holding experts
/// only (`core_share` 1, the shared expert on the mixer): the role the trial at load keeps
/// on the two development cards.
fn start_drafting_experts_only(seed: u64) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(Placement::Shared);
    let gguf = Gguf::open(gguf_path(seed)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(Placement::Shared, n_layer, 16, MAX_ROWS, MAX_ROWS);
    opts.spread = Spread::Tensor {
        mixer: Some(0),
        core_share: Some(1.0),
        shared_on_mixer: Some(true),
        worker_shares: None,
    };
    let inner = open_mixture(gguf, Some(&draft_path(seed)), &devices, opts, CELLS);
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    (runtime, inner)
}

/// A second device that holds experts only runs draft windows: it keeps nothing for them
/// and their commit has nothing to do there (it refused them, which took the model down
/// once the trial at load chose that role, 2026-11-23). Drafts change no greedy token.
#[test]
fn a_worker_of_experts_only_runs_draft_windows() {
    if !enabled() || device_count().expect("the CUDA driver") < 2 {
        return;
    }
    let mut repeats = prompt(12, 5);
    repeats.extend_from_within(..);
    let (runtime, model) = start_drafting_experts_only(2);
    warm(&model);
    let drafted = ask(&runtime, 1, &repeats, 60);
    let again = ask(&runtime, 2, &repeats, 60);
    let (undrafted, _) = ask_sampled(
        &runtime,
        3,
        &repeats,
        60,
        Sampling { temperature: Some(0.0), ..Sampling::default() },
        false,
    );
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    runtime.shutdown();
    eprintln!(
        "RES experts only: draft rows {}, accepted {}, rejected {}",
        counters.draft_rows, counters.drafts_accepted, counters.drafts_rejected
    );
    assert!(counters.draft_rows > 0, "no draft window ran");
    assert_eq!(drafted, undrafted, "drafts changed a greedy reply");
    assert_eq!(again, undrafted, "accepted drafts changed a greedy reply");
}

/// The tokens of the text `t5 t9 ...` a request wrote.
fn tokens_of(text: &str) -> Vec<u32> {
    text.split_whitespace().map(|w| w[1..].parse().unwrap()).collect()
}

fn ask(runtime: &Runtime, id: u64, prompt: &[u32], max_tokens: u32) -> Vec<u32> {
    let rx = submit(runtime, id, prompt, max_tokens);
    rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
}

/// The tokens a request with the sampler settings `sampling` wrote, with the
/// probabilities it reported, and whether drafts were allowed for it.
fn ask_sampled(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
    sampling: Sampling,
    draft: bool,
) -> Said {
    let rx = submit_sampled(runtime, id, prompt, max_tokens, sampling, draft);
    rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
}

/// The tokens a request wrote and the probabilities it reported.
type Said = (Vec<u32>, Vec<TokenProbs>);

/// [`ask_sampled`] without waiting for the answer.
fn submit_sampled(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
    sampling: Sampling,
    draft: bool,
) -> mpsc::Receiver<Result<Said, String>> {
    let (tx, rx) = mpsc::channel();
    let said = Arc::new(Mutex::new((String::new(), Vec::new())));
    let sink = {
        let said = said.clone();
        EventSink::new(move |event| {
            match event {
                Event::Text(piece) => said.lock().unwrap().0.push_str(&piece),
                Event::Logprobs(probs) => said.lock().unwrap().1.extend(probs),
                Event::Progress(_) | Event::Generated(_) => {}
                Event::Done { .. } => {
                    let (text, probs) = std::mem::take(&mut *said.lock().unwrap());
                    let _ = tx.send(Ok((tokens_of(&text), probs)));
                }
                Event::Error(error) => {
                    let _ = tx.send(Err(error.to_string()));
                }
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
                sampling,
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
    rx
}

/// Puts every expert into a VRAM slot.
///
/// An expert that is in no slot is computed on the CPU or uploaded, whichever
/// the measured costs say at that moment, and the CPU's arithmetic is not the
/// device's: a made-up model has near ties that the difference flips. What a
/// test compares with the session's answer, whose experts all have slots, is
/// therefore an answer from a store that was filled.
fn warm<B: MixtureGpu>(model: &Mixture<B>) {
    let n_experts = model.shape().experts().count as u32;
    model
        .fill(&mut |_| (0..n_experts).collect())
        .expect("the parts are open")
        .expect("the tiers fill");
    let (vram_slots, _, _) = model.expert_slots().expect("the parts are open");
    assert!(
        vram_slots >= model.shape().n_layer() * model.shape().experts().count,
        "every expert has a slot"
    );
    if let Some((vram_slots, _)) = model.mtp_slots() {
        assert!(vram_slots >= model.shape().experts().count, "every expert of the MTP block");
    }
    model.take_store_stats();
}

/// No expert a step picked since `warm` was missing from its slot.
fn assert_nothing_missed<B: MixtureGpu>(model: &Mixture<B>, what: &str) {
    let stats = model.take_store_stats().expect("the parts are open");
    assert!(stats.picks > 0 && stats.picks == stats.hits, "{what}: {stats:?}");
}

fn submit(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
) -> mpsc::Receiver<Result<Vec<u32>, String>> {
    let words: Vec<String> = prompt.iter().map(|t| format!("t{t}")).collect();
    submit_text(runtime, id, words.join(" "), max_tokens)
}

/// [`submit`] of a prompt written out: `t5 t9 ...`, and `img` for [`pictured`]'s image.
fn submit_text(
    runtime: &Runtime,
    id: u64,
    prompt: String,
    max_tokens: u32,
) -> mpsc::Receiver<Result<Vec<u32>, String>> {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let sink = {
        let text = text.clone();
        EventSink::new(move |event| {
            match event {
                Event::Text(piece) => text.lock().unwrap().push_str(&piece),
                Event::Done { .. } => {
                    let _ = tx.send(Ok(tokens_of(&text.lock().unwrap())));
                }
                Event::Error(error) => {
                    let _ = tx.send(Err(error.to_string()));
                }
                Event::Logprobs(_) | Event::Progress(_) | Event::Generated(_) => {}
            }
            true
        })
    };
    runtime
        .submit(
            GenerateRequest {
                lora: None,
                model: "made".into(),
                prompt: Prompt::Text(prompt),
                sampling: Sampling::default(),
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
    rx
}

/// The greedy tokens the session writes after `prompt`.
fn session_answer(seed: u64, placement: Placement, prompt: &[u32], n: usize) -> Vec<u32> {
    session_answer_near(seed, placement, prompt, n, None)
}

/// [`session_answer`] with the K and V of the pages from `near` on in host memory.
fn session_answer_near(
    seed: u64,
    placement: Placement,
    prompt: &[u32],
    n: usize,
    near: Option<u32>,
) -> Vec<u32> {
    session_answer_far(seed, placement, prompt, n, (near, 0)).0
}

/// [`session_answer_near`] with copies in VRAM of `far_copies` far blocks a layer (#318), and
/// what the copies counted over the parts (none where no part keeps any).
fn session_answer_far(
    seed: u64,
    placement: Placement,
    prompt: &[u32],
    n: usize,
    (near, far_copies): (Option<u32>, u32),
) -> (Vec<u32>, Option<ares_gpu::FarCounters>) {
    let devices = open_devices(placement);
    let gguf = Gguf::open(gguf_path(seed)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let (shape, tensors) = common::described(&gguf);
    let mut model = options(placement, c.n_layer, 0, MAX_ROWS, MAX_ROWS);
    model.part.near_pages = near;
    model.part.far_copies = far_copies;
    let opts = SessionOptions { model, ram_tier: Some(64 << 20), ..SessionOptions::default() };
    let mut session =
        Session::open(&gguf, &shape, &tensors, devices, opts).expect("the session opens");
    let n_expert = c.experts().count as u32;
    session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
    let chunks = prompt.chunks(MAX_ROWS as usize).count();
    let mut pick = 0;
    for (i, chunk) in prompt.chunks(MAX_ROWS as usize).enumerate() {
        let wanted = if i + 1 == chunks { Wanted::Last } else { Wanted::None };
        let picks =
            session.step(&[Rows { slot: 0, tokens: chunk, direct: true, wanted }]).expect("a step");
        pick = picks.first().copied().unwrap_or(pick);
    }
    let mut answer = vec![pick];
    while answer.len() < n {
        let token = [answer[answer.len() - 1]];
        let picks = session
            .step(&[Rows { slot: 0, tokens: &token, direct: true, wanted: Wanted::Last }])
            .expect("a step");
        answer.push(picks[0]);
    }
    let mut counters = None;
    for part in session.parts() {
        if let Some(c) = part.far_counters().expect("the counters") {
            *counters.get_or_insert_with(ares_gpu::FarCounters::default) += c;
        }
    }
    (answer, counters)
}

/// The greedy tokens the CPU reference writes after `prompt`.
fn reference_answer(seed: u64, prompt: &[u32], n: usize) -> Vec<u32> {
    reference_answer_at(&gguf_path(seed), prompt, n)
}

/// [`reference_answer`] for the model file at `path`.
fn reference_answer_at(path: &std::path::Path, prompt: &[u32], n: usize) -> Vec<u32> {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut state = SequenceState::new(&c);
    let arg_max = |row: &[f32]| {
        row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
    };
    let mut window = reference.window(&state, prompt, LogitRows::All).unwrap();
    reference.commit(&mut state, &window, prompt.len()).unwrap();
    let mut answer = vec![arg_max(window.logits_of(prompt.len() - 1).unwrap())];
    while answer.len() < n {
        let token = [answer[answer.len() - 1]];
        window = reference.window(&state, &token, LogitRows::Last).unwrap();
        reference.commit(&mut state, &window, 1).unwrap();
        answer.push(arg_max(window.logits_of(0).unwrap()));
    }
    answer
}

/// The error of the logits of a made-up model on the device that makes a near tie
/// ([`is_near_best`]): the bound of the residual after a layer of the shipped types against the
/// reference's in `qwen4exp_device` (4e-2, relative RMS), which lets an answer's token fall
/// behind the reference's most likely one by 0.13 of the RMS of the row's logits. (A prompt of
/// 480 rows read layer by layer began its answer with the reference's second token once, 0.07
/// behind: 3.393 against 3.496, the third at 2.721, the RMS 1.455.)
const LOGIT_ERROR: f64 = 4e-2;

/// How many near ties ([`LOGIT_ERROR`]'s 0.13 of the RMS) a later token of an answer may fall
/// behind the most likely one of the reference, exact or rounding as the kernels do (#168), where
/// the prompt ran in wide steps or a pass layer by layer
/// ([`assert_near_the_reference_after_drift`]; every other answer is held to one). The
/// device's routers part from the reference's at near ties within the prompt (the first 3e-4 to
/// 5e-4 of the RMS apart, `picks_that_are_not_the_references_are_near_ties`), and the rows after
/// read other experts: a later token of the answer then lies further behind than one step's
/// error, the more so the longer the prompt. The furthest seen (the RTX 4070 and RTX 3060,
/// 2026-12-15, every test of this file once and the types' test 20 times): 0.301 behind the
/// exact reference and 0.328 behind the rounding one (a prompt passed layer by layer, token 11),
/// 0.244 and 0.183 (iq3_s and iq4_xs, token 10). The greedy answer of the made-up model of
/// another seed has one token 0.625 behind and the other 15 from 1.45 to 5.0
/// ([`the_judge_refuses_the_answer_of_another_model`]).
const DRIFT: f64 = 3.0;

/// [`LOGIT_ERROR`] for a draft of the MTP block: the block reads the residual after the model's
/// last layer, whose difference from the reference's is that of every layer before it, and adds
/// its own layer. Its first links fell up to 0.131 of the RMS behind the reference's draft at
/// near ties (both devices on every layer, 2026-11-28), against 0.13 at [`LOGIT_ERROR`]; the
/// tokens that were clearly worse fell 0.62 and more behind. 6e-2 lets a draft fall 0.19 behind.
const MTP_LOGIT_ERROR: f64 = 6e-2;

/// Fails the test unless `answer`, the greedy tokens an engine wrote after `prompt` on the
/// made-up model in the file at `path`, is what the CPU reference writes up to near ties: the
/// reference reads the prompt and then the answer's own tokens, and each token of the answer
/// must be the reference's most likely one at its row or a near tie of it
/// ([`is_near_best`] at [`LOGIT_ERROR`]). The device's arithmetic is not the reference's, and a
/// made-up model has near ties that the difference flips, after which the two texts part;
/// read along the answer, the reference judges every token of it all the same.
///
/// Says how far the token furthest behind is. For an answer whose prompt ran in wide steps or a
/// pass layer by layer, see [`assert_near_the_reference_after_drift`].
fn assert_near_the_reference(what: &str, path: &std::path::Path, prompt: &[u32], answer: &[u32]) {
    if let Err(e) = judge(what, path, prompt, answer, false) {
        panic!("{e}");
    }
}

/// [`assert_near_the_reference`] for an answer whose prompt ran in wide steps or was passed layer
/// by layer: a token also passes where the reference, exact or rounding the activations of its
/// products as the decode kernels do (`Reference::round_activations`, #168), has it within
/// [`DRIFT`] near ties. Read along a long prompt, the routers' near ties that the rounding flips
/// move a later row's logits further than one step's error. Every other answer is held to one
/// near tie of the exact reference, so that a fault of decode or of the error paths that moves a
/// token past it still fails.
fn assert_near_the_reference_after_drift(
    what: &str,
    path: &std::path::Path,
    prompt: &[u32],
    answer: &[u32],
) {
    if let Err(e) = judge(what, path, prompt, answer, true) {
        panic!("{e}");
    }
}

/// [`assert_near_the_reference`]'s judgement, or with `drifts`
/// [`assert_near_the_reference_after_drift`]'s: the first token that is no near tie, by name.
fn judge(
    what: &str,
    path: &std::path::Path,
    prompt: &[u32],
    answer: &[u32],
    drifts: bool,
) -> Result<(), String> {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let all: Vec<u32> = prompt.iter().chain(answer).copied().collect();
    // How far each token of the answer is behind the most likely one of `reference`, read along.
    let behind = |reference: Reference<'_, '_>| -> Vec<(f64, u32)> {
        let window = reference
            .keep_residual(false)
            .window(&SequenceState::new(&c), &all, LogitRows::All)
            .unwrap();
        (0..answer.len())
            .map(|i| {
                let logits = window.logits_of(prompt.len() - 1 + i).unwrap();
                let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
                (behind_the_best(logits, answer[i]), best.map_or(0, |(t, _)| t as u32))
            })
            .collect()
    };
    let exact = behind(Reference::new(&c, &w));
    // Without drift a token is judged by the exact reference alone, at one near tie.
    let rounded = if drifts {
        behind(Reference::new(&c, &w).round_activations(&RoundedPart::ALL))
    } else {
        exact.clone()
    };
    let bound = 3.0 * LOGIT_ERROR + 1e-2;
    let drifted = if drifts { DRIFT * bound } else { bound };
    let (mut worst, mut at, mut by_rounding) = (0.0f64, 0, 0);
    for (i, (&token, (&(exact, best), &(rounded, rounded_best)))) in
        answer.iter().zip(exact.iter().zip(&rounded)).enumerate()
    {
        if exact > worst {
            (worst, at) = (exact, i);
        }
        if exact > bound {
            by_rounding += 1;
        }
        if exact > bound && exact.min(rounded) > drifted {
            return Err(format!(
                "{what}: token {i} of {answer:?} is {token}, which the reference has {exact:.3} of \
                 the RMS behind its most likely, {best}, and the reference rounding as the \
                 kernels do {rounded:.3} behind its {rounded_best} (a near tie is up to \
                 {bound:.3}, after drift {drifted:.3})"
            ));
        }
    }
    eprintln!(
        "TIE {what}: every token of {} is the reference's most likely one or a near tie ({} only \
         of the reference rounding as the kernels do); the furthest behind the reference's is \
         token {at}, {worst:.3} of the RMS",
        answer.len(),
        by_rounding,
    );
    Ok(())
}

/// The judge of [`assert_near_the_reference`] refuses the answer of another model (on the host):
/// the greedy answer of the made-up model of another seed is no answer of this one up to near
/// ties, by the exact reference nor by the one rounding as the kernels do; the model's own
/// greedy answer is.
#[test]
fn the_judge_refuses_the_answer_of_another_model() {
    let prompt = prompt(40, 5);
    let (ours, theirs) = (
        gguf_path_of(1, GgmlType::Q4_K, GgmlType::Q8_0),
        gguf_path_of(2, GgmlType::Q4_K, GgmlType::Q8_0),
    );
    let greedy = |path: &std::path::Path| reference_answer_at(path, &prompt, 16);
    judge("its own answer", &ours, &prompt, &greedy(&ours), true).unwrap();
    let error = judge("another model's", &ours, &prompt, &greedy(&theirs), true).unwrap_err();
    assert!(error.contains("another model's: token"), "{error}");
    // How far each token of the other model's answer lies behind the rounding reference's.
    let theirs = greedy(&theirs);
    let gguf = Gguf::open(&ours).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let all: Vec<u32> = prompt.iter().chain(&theirs).copied().collect();
    let window = Reference::new(&c, &w)
        .round_activations(&RoundedPart::ALL)
        .window(&SequenceState::new(&c), &all, LogitRows::All)
        .unwrap();
    let mut behind: Vec<f64> = (0..theirs.len())
        .map(|i| behind_the_best(window.logits_of(prompt.len() - 1 + i).unwrap(), theirs[i]))
        .collect();
    behind.sort_by(f64::total_cmp);
    eprintln!("REFUSED another model's tokens behind the rounding reference's: {behind:.3?}");
    // 2026-12-15: the nearest 0.625, the next 1.447; [`DRIFT`] lets a token fall 0.39 behind.
    let drifted = DRIFT * (3.0 * LOGIT_ERROR + 1e-2);
    assert!(behind[1] > 2.0 * drifted, "{behind:.3?}");
}

/// How many chains of `chains` drafted along `answer`, written after `prompt` with the MTP
/// block. A chain's first link guesses the token at the cell `position`, the answer's token
/// `position - prompt.len()`, and follows the chain's `token`, the token before it (which tells
/// the chains of another sequence apart).
fn chains_along(prompt: &[u32], answer: &[u32], chains: &[MtpDrafted]) -> usize {
    let along = |chain: &MtpDrafted| {
        let Some(first) = (chain.position as usize).checked_sub(prompt.len()) else {
            return false;
        };
        let before = if first == 0 { prompt.last() } else { answer.get(first - 1) };
        first < answer.len() && before == Some(&chain.token)
    };
    chains.iter().filter(|chain| along(chain)).count()
}

/// Asserts that `plain` and `drafted`, the answers to `prompt` without the MTP block and with it
/// (whose chains are `chains`), are both what the model writes, and gives how many chains drafted
/// along `drafted`. Every token of both is judged, before the one where they part and after it:
/// it must be a near tie of the reference's most likely one, exact or rounding as the decode
/// kernels do
/// ([`assert_near_the_reference_after_drift`]). A draft accepted wrongly puts a token that is not
/// the model's into the sequence (2026-12-08: with every first draft accepted, at the 6th token,
/// 1.40 of the RMS behind the reference's).
///
/// That the answers part says nothing about the drafts. Beside or after a pass, and in every
/// step with misses the CPU computes, two runs flip near ties without any draft: which experts
/// lie in VRAM then is a matter of time, and the CPU rounds a row of a wide step that the device
/// does not. The near tie need not be one of the logits. It can be one of the indexer's scores,
/// where the made-up model reads two blocks of four cells: the row then reads other cells, and
/// its logits move by half their RMS at once. `prompt(12, 8)` has such a row at its answer's 33rd
/// token: 55 lies 0.432 of the RMS behind 66 by the exact reference, whose row reads block 4 at
/// a score of 11.73 against 11.65 of block 6, and 66 lies 0.246 behind 55 by the rounding one,
/// 11.56 against 11.62
/// ([`the_block_a_row_reads_at_a_near_tie_decides_its_token_without_any_draft`]). Drafts may
/// shift how often each comes out (55 against 66 on two cards: 21 to 10 runs with drafts, 8 to 21
/// without), probably because the loan takes the block's slots first and more of the model's
/// experts stay in VRAM; that was not measured.
///
/// This judge alone is not enough: a commit broken in a single step put a token only 0.405 of the
/// RMS behind, close to its bound of 0.39. The bits of an answer with drafts beside a pass are
/// held by [`drafts_beside_a_pass_leave_the_bits_of_an_answer_written_alone`].
fn assert_drafts_change_no_token(
    what: &str,
    path: &std::path::Path,
    prompt: &[u32],
    (plain, drafted): (&[u32], &[u32]),
    chains: &[MtpDrafted],
) -> usize {
    assert_eq!(plain.len(), drafted.len(), "{what}: the answers' lengths");
    let parted = plain.iter().zip(drafted).position(|(a, b)| a != b);
    let within = chains_along(prompt, drafted, chains);
    match parted {
        None => eprintln!("TIE {what}: the answers are the same, {within} chains drafted"),
        Some(at) => eprintln!(
            "TIE {what}: the answers part at token {at}, {} without drafts and {} with them; \
             {within} chains drafted",
            plain[at], drafted[at]
        ),
    }
    let without = format!("{what}, without drafts");
    assert_near_the_reference_after_drift(&without, path, prompt, plain);
    assert_near_the_reference_after_drift(&format!("{what}, with drafts"), path, prompt, drafted);
    within
}

/// A prompt of `n` tokens of the vocabulary, from a seed.
fn prompt(n: usize, seed: u64) -> Vec<u32> {
    Shape::small().tokens(n, seed).into_iter().map(|t| t % 80 + 10).collect()
}

/// A chat template with the structure of the Qwen3.x ones as far as thinking
/// goes: the reasoning of an assistant turn between think tags, and a prompt
/// that opens the block or closes an empty one.
const THINKING_TEMPLATE: &str = r#"
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
    {%- else %}
        {%- set reasoning = (message.reasoning_content if message.reasoning_content is string else '')|trim %}
        {{- '<|im_start|>assistant\n<think>\n' + reasoning + '\n</think>\n\n' + message.content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
"#;

/// What a model with `template` says about its chat when it is set up with
/// `chat`.
fn declared(template: Option<&str>, chat: ChatOptions) -> Option<ChatFormat> {
    let devices = open_devices(Placement::One);
    let gguf = Gguf::open(gguf_path(1)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(Placement::One, n_layer, 16, MAX_ROWS, MAX_ROWS);
    Mixture::new(gguf, byte_tokenizer(template), "made", &devices, opts, CELLS)
        .unwrap()
        .with_chat_options(chat)
        .chat_format()
}

#[test]
fn the_model_declares_what_its_template_says_about_thinking() {
    if !enabled() {
        return;
    }
    let ChatFormat { thinking, .. } = declared(Some(THINKING_TEMPLATE), ChatOptions::default())
        .expect("a model with a template declares its format");
    let format = thinking.expect("the template thinks");
    assert_eq!(format.start, "<think>\n");
    assert_eq!(format.end, "\n</think>\n\n");
    assert_eq!(format.prompt_on, "<think>\n");
    assert_eq!(format.prompt_off, "<think>\n\n</think>\n\n");
    assert!(format.on_by_default && format.switchable());

    // Whether the model thinks when a request does not say is what the server
    // started it with.
    let off = ChatOptions {
        variables: vec![("enable_thinking".to_owned(), Json::Bool(false))],
        ..ChatOptions::default()
    };
    let format = declared(Some(THINKING_TEMPLATE), off).unwrap().thinking.unwrap();
    assert!(!format.on_by_default);

    // A file without a template declares no thinking.
    assert_eq!(declared(None, ChatOptions::default()).unwrap().thinking, None);
}

#[test]
fn the_runtime_answers_as_the_session_does_in_every_placement() {
    if !enabled() {
        return;
    }
    let prompt = prompt(21, 3);
    for placement in placements() {
        let want = session_answer(1, placement, &prompt, 24);
        // Without the prefix cache: with it, the second answer would read the
        // cells the first one computed with experts that were fetched, the
        // CPU's arithmetic for the missed ones among them.
        let path = gguf_path(1);
        let config = RuntimeConfig::default();
        let (runtime, model) = start_with(&path, None, placement, 16, config, MAX_ROWS, Cache::Off);
        // The first answer comes from experts that are fetched: the same
        // text up to a near tie. The settled one is the session's.
        let first = ask(&runtime, 1, &prompt, 24);
        warm(&model);
        let got = ask(&runtime, 2, &prompt, 24);
        assert_nothing_missed(&model, "the answer with filled tiers");
        runtime.shutdown();
        eprintln!(
            "RES {placement:?}: {} tokens equal the session's; the first answer agrees in {} of them",
            got.len(),
            first.iter().zip(&want).filter(|(a, b)| a == b).count()
        );
        assert_eq!(got, want, "{placement:?}: the runtime says something else than the session");
        assert_eq!(first[..5], want[..5], "{placement:?}: the answer with fetched experts");
    }
}

/// [`start_with`] for the model file at `path` without a draft block or the prefix cache,
/// with steps of up to `rows` rows of which those wider than `own` run on VRAM the expert
/// slots lend, and the K and V of the pages from `near` on in page-locked host memory
/// (`blocks/far.rs`) when `near` is given.
fn start_near(
    path: &std::path::Path,
    placement: Placement,
    rows: (u32, u32),
    kv: CacheFormat,
    near: Option<u32>,
) -> (Runtime, Arc<Mixture>) {
    start_near_serving(path, placement, rows, kv, near, Serve::Measured)
}

/// [`start_near`] with the misses served as `serve` says.
fn start_near_serving(
    path: &std::path::Path,
    placement: Placement,
    rows: (u32, u32),
    kv: CacheFormat,
    near: Option<u32>,
    serve: Serve,
) -> (Runtime, Arc<Mixture>) {
    start_near_on(open_devices(placement), path, placement, rows, kv, near, serve, CELLS)
}

/// [`start_near_serving`] on `devices` of any backend, the ones `placement` names, with
/// sequences of up to `cells` cells.
#[allow(clippy::too_many_arguments)]
fn start_near_on<D: GpuDevice>(
    devices: Vec<D>,
    path: &std::path::Path,
    placement: Placement,
    (rows, own): (u32, u32),
    kv: CacheFormat,
    near: Option<u32>,
    serve: Serve,
    cells: u32,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let pages = 16;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, rows);
    opts.part.own_rows = own;
    opts.part.near_pages = near;
    opts.part.kv = (kv, kv);
    opts.part.cells = cells;
    opts.serve = serve;
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, cells).unwrap());
    let config =
        RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..RuntimeConfig::default() };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::Off));
    let mut gpu = GpuConfig::new(&config, &*model);
    // Room for the tier of experts and the K and V beyond VRAM next to what the
    // executor needs.
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// A request that ends with its prompt read on lent VRAM leaves the engine idle: the loan goes
/// back then, not at the next step (`Model::idle`), so that the tiers have their slots.
#[test]
fn a_loan_goes_back_when_the_engine_idles() {
    if !enabled() {
        return;
    }
    let prompt = prompt(300, 7);
    let lending = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for placement in placements() {
        let (runtime, model) = start_near_serving(
            &lending,
            placement,
            (LENT_ROWS, MAX_ROWS),
            CacheFormat::Q8,
            None,
            Serve::Stream,
        );
        ask(&runtime, 1, &prompt, 1);
        let begun = std::time::Instant::now();
        while model.holds_loan() == Some(true) && begun.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let stats = model.take_store_stats().expect("the parts are open");
        assert!(stats.scratch_loans > 0, "{placement:?}: the prompt ran on no loan");
        assert_eq!(model.holds_loan(), Some(false), "{placement:?}: the loan stayed while idle");
        runtime.shutdown();
    }
}

/// The K and V of the pages beyond the first lie in page-locked host memory, which the
/// device reads and writes over its link (`blocks/far.rs`): a prompt of three pages answers
/// with the same tokens as with every page in VRAM, in steps of the decode kernels and in
/// wide steps, in every placement. The kernels read the same bytes from another address, so
/// with every expert in a slot the answers are the same token for token, also with K and V in
/// `q6`, whose tiles are converted into the far pool as they leave the newest cells. Wide steps
/// on lent VRAM read a copy of a layer's far entries; their slots lend, so experts are fetched
/// there: with every miss uploaded, they answer token for token as with every page in VRAM.
#[test]
fn k_and_v_beyond_vram_change_no_token() {
    if !enabled() {
        return;
    }
    let prompt = prompt(300, 7);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    // Experts in BF16, whose slots lend enough for a few wide steps' scratch.
    let lending = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&lending, &prompt, 16);
    for placement in placements() {
        let cases = [
            (MAX_ROWS, CacheFormat::Q8),
            (WIDE_ROWS, CacheFormat::Q8),
            (MAX_ROWS, CacheFormat::Q6),
        ];
        for (rows, kv) in cases {
            let (mut answers, mut exact) = (Vec::new(), true);
            for near in [None, Some(1)] {
                let (runtime, model) = start_near(&gguf_path(1), placement, (rows, 0), kv, near);
                let _ = ask(&runtime, 1, &prompt, 24);
                // Where the slots of wide steps leave some expert without a slot (two
                // devices by layers), misses are served by the CPU or uploaded as the
                // costs say, and the answers agree only up to near ties.
                exact &= fill_every_slot(&model);
                let got = ask(&runtime, 2, &prompt, 24);
                if exact {
                    assert_nothing_missed(&model, "the answer with filled tiers");
                }
                runtime.shutdown();
                answers.push(got);
            }
            eprintln!(
                "FAR {placement:?}, steps of {rows} rows, K and V {kv:?}: {} of {} tokens as \
                 with every page in VRAM{}",
                leading(&answers[0], &answers[1]),
                answers[0].len(),
                if exact { "" } else { " (experts missed)" }
            );
            if exact {
                assert_eq!(answers[1], answers[0], "{placement:?}, {rows} rows, {kv:?}");
            } else {
                assert!(leading(&answers[1], &answers[0]) >= 2, "{placement:?}, {rows} rows");
            }
        }
        // Every miss of the lent steps uploaded: the GPU computes every expert. Where the CPU
        // takes a share of their misses, lent steps answer one of two first tokens here, every
        // page in VRAM or not: the prompt's rows meet near ties of the routers and the attention
        // selection that the int8 rows of the CPU's share tip in some runs (see "Two first
        // tokens after lent steps" in `docs/dev/experiments/flash-next-prompts.md`; the test
        // `lent_steps_with_the_cpus_share_give_the_reference_token_run_after_run` covers that
        // share on another prompt).
        let mut lent = Vec::new();
        for near in [None, Some(1)] {
            let (runtime, model) = start_near_serving(
                &lending,
                placement,
                (LENT_ROWS, MAX_ROWS),
                CacheFormat::Q8,
                near,
                Serve::Stream,
            );
            assert_eq!(runtime_rows(&model), (LENT_ROWS, MAX_ROWS));
            lent.push(ask(&runtime, 1, &prompt, 16));
            let stats = model.take_store_stats().expect("the parts are open");
            runtime.shutdown();
            assert!(stats.scratch_loans > 0, "{placement:?}: the prompt ran on no loan");
        }
        eprintln!(
            "FAR {placement:?}, lent steps of {LENT_ROWS} rows: {} and {} tokens as the \
             reference's (every page in VRAM, K and V beyond the first page in RAM), {} alike",
            leading(&lent[0], &reference),
            leading(&lent[1], &reference),
            leading(&lent[0], &lent[1])
        );
        let what = format!("{placement:?}, lent steps");
        assert_near_the_reference_after_drift(&what, &lending, &prompt, &lent[0]);
        assert_eq!(lent[1], lent[0], "{placement:?}: lent steps with K and V beyond VRAM");
        // The session with its pages beyond the first in RAM says what the session says.
        let want = session_answer(1, placement, &prompt, 24);
        assert_eq!(session_answer_near(1, placement, &prompt, 24, Some(1)), want, "{placement:?}");
    }
}

/// The copies in VRAM of the far blocks the decode steps read (#318) change no token: with every
/// page but the first in RAM, a session writes the same tokens with copies as without (a row
/// reads the same bytes from the copy as from the far pool), its decode steps beyond the
/// indexer's dense limit find most blocks they read among the copies, and every part with
/// attention layers keeps some.
#[test]
fn copies_of_far_blocks_change_no_token() {
    if !enabled() {
        return;
    }
    let prompt = prompt(300, 7);
    for placement in placements() {
        let (want, none) = session_answer_far(1, placement, &prompt, 24, (Some(1), 0));
        assert_eq!(none, None, "{placement:?}: copies where none were asked for");
        let (got, counters) = session_answer_far(1, placement, &prompt, 24, (Some(1), 1024));
        assert_eq!(got, want, "{placement:?}: tokens with copies of the far blocks");
        let counters = counters.expect("copies of far blocks");
        eprintln!("FAR COPIES {placement:?}: {counters:?}");
        assert!(counters.calls > 0 && counters.lookups > 0, "{placement:?}: {counters:?}");
        assert!(counters.hits() * 2 > counters.lookups, "{placement:?}: few hits, {counters:?}");
        assert_eq!(counters.short, 0, "{placement:?}: {counters:?}");
    }
}

/// Fills the tiers as [`warm`] does; whether every expert has a slot in VRAM.
fn fill_every_slot<B: MixtureGpu>(model: &Mixture<B>) -> bool {
    let n_experts = model.shape().experts().count as u32;
    model
        .fill(&mut |_| (0..n_experts).collect())
        .expect("the parts are open")
        .expect("the tiers fill");
    let (vram_slots, _, _) = model.expert_slots().expect("the parts are open");
    model.take_store_stats();
    vram_slots >= model.shape().n_layer() * model.shape().experts().count
}

/// [`k_and_v_beyond_vram_change_no_token`] on one Vulkan device (`ARES_TEST_VULKAN`): each
/// locked piece of the far pool is an import at an address of its own there, which the shaders
/// find through a table of the pieces (`ares_vulkan::FarTable`). In steps of the decode kernels,
/// with K and V in `q8` (rows written straight into the
/// far pool) and `q6` (tiles converted into it), and every expert in a slot, a prompt of three
/// pages answers token for token as with every page in VRAM, as CUDA's far pool does; and so
/// does a prompt of twelve pages, whose far pages lie in several pieces of the pool.
#[test]
fn k_and_v_beyond_vram_change_no_token_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for (tokens, cells) in [(300, CELLS), (1500, 2048)] {
        let prompt = prompt(tokens, 7);
        let reference = (tokens == 300).then(|| reference_answer_at(&gguf_path(1), &prompt, 16));
        for kv in [CacheFormat::Q8, CacheFormat::Q6] {
            let mut answers = Vec::new();
            for near in [None, Some(1)] {
                let (runtime, model) = start_near_on(
                    vec![device.clone()],
                    &gguf_path(1),
                    Placement::One,
                    (MAX_ROWS, 0),
                    kv,
                    near,
                    Serve::Measured,
                    cells,
                );
                let _ = ask(&runtime, 1, &prompt, 24);
                assert!(fill_every_slot(&model), "every expert has a slot on one device");
                let got = ask(&runtime, 2, &prompt, 24);
                assert_nothing_missed(&model, "the answer with filled tiers");
                runtime.shutdown();
                answers.push(got);
            }
            eprintln!(
                "FAR on Vulkan, a prompt of {tokens}, K and V {kv:?}: {} of {} tokens as with \
                 every page in VRAM{}",
                leading(&answers[0], &answers[1]),
                answers[0].len(),
                reference.as_ref().map_or(String::new(), |r| format!(
                    ", {} of {} as the reference",
                    leading(&answers[1], r),
                    r.len()
                ))
            );
            assert_eq!(answers[1], answers[0], "Vulkan, a prompt of {tokens}, K and V {kv:?}");
        }
    }
}

/// A prompt read in slices of up to 64 rows, on the many-row kernels, with every expert
/// fetched (none has a slot when the model starts), in every placement: the answer starts as
/// the CPU reference's does. (Later tokens of a made-up model's answer follow near ties, which
/// every difference of arithmetic flips; the numbers printed say how far each agrees.)
#[test]
fn a_prompt_read_in_wide_steps_gives_the_reference_answer() {
    if !enabled() {
        return;
    }
    let prompt = prompt(200, 5);
    let reference = reference_answer(1, &prompt, 16);
    for placement in placements() {
        let eight = session_answer(1, placement, &prompt, 16);
        let (runtime, model) = start_rows(1, placement, 16, RuntimeConfig::default(), WIDE_ROWS);
        let got = ask(&runtime, 1, &prompt, 16);
        let wide = model.wide_stats().expect("the parts are open");
        runtime.shutdown();
        let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        eprintln!(
            "WIDE {placement:?}: {} tokens as the reference's before the first difference \
             (steps of eight rows: {}); {} layers of wide steps picked {} experts, {} without a \
             slot, in {} more rounds",
            leading(&got, &reference),
            leading(&eight, &reference),
            wide.layers,
            wide.picked,
            wide.missing,
            wide.extra_rounds
        );
        assert!(wide.layers > 0, "{placement:?}: the prompt ran in no wide step");
        assert!(wide.missing > 0, "{placement:?}: no expert was fetched");
        assert_near_the_reference_after_drift(
            &format!("{placement:?}"),
            &gguf_path(1),
            &prompt,
            &got,
        );
    }
}

/// A step of more rows than one launch of the block scores holds (256) scores and selects them
/// a few hundred at a time: a prompt of 480 tokens read in one step answers as the CPU
/// reference does, in every placement (later tokens follow near ties, as in the test above).
#[test]
fn a_wide_step_scores_its_rows_a_few_hundred_at_a_time() {
    if !enabled() {
        return;
    }
    let prompt = prompt(480, 9);
    let reference = reference_answer(1, &prompt, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        let (runtime, model) = start_rows(1, placement, 16, RuntimeConfig::default(), 512);
        let got = ask(&runtime, 1, &prompt, 16);
        let wide = model.wide_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "SCORES {placement:?}: {} tokens as the reference's before the first difference",
            leading(&got, &reference)
        );
        assert!(wide.layers > 0, "{placement:?}: the prompt ran in no wide step");
        assert_near_the_reference_after_drift(
            &format!("{placement:?}"),
            &gguf_path(1),
            &prompt,
            &got,
        );
    }
}

/// A prompt read alone runs in wide steps of more rows than the parts' own scratch holds,
/// on VRAM the expert slots lend for it (`expert_store/scratch.rs`), in every placement: it
/// answers as the same prompt read in steps of the own scratch does (both start as the CPU
/// reference's answer; later tokens of a made-up model follow near ties, which the order of
/// the experts' sums in a wide step flips), and the slots lend for the prompt and take the
/// VRAM back after it.
#[test]
fn a_prompt_read_alone_runs_on_vram_the_expert_slots_lend() {
    if !enabled() {
        return;
    }
    let prompt = prompt(200, 5);
    // Experts in BF16, whose slots lend enough for a few wide steps' scratch.
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&path, &prompt, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        let (runtime, _) = start_at(&path, placement, 16, RuntimeConfig::default(), WIDE_ROWS);
        let own = ask(&runtime, 1, &prompt, 16);
        runtime.shutdown();
        // Steps of 32 rows on the loan, of eight in the parts' own memory.
        let (runtime, model) = start_lending(&path, placement, 16, LENT_ROWS, MAX_ROWS);
        assert_eq!(runtime_rows(&model), (LENT_ROWS, MAX_ROWS));
        let lent = ask(&runtime, 1, &prompt, 16);
        // Asked again, the same conversation reads its prompt from the cache and
        // the steps run in the parts' own memory.
        let again = ask(&runtime, 2, &prompt, 16);
        let stats = model.take_store_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "LENT {placement:?}: {} tokens as the reference's before the first difference (own \
             scratch: {}), {} as the own scratch's; {} loans, {} experts moved out of the lent \
             slots",
            leading(&lent, &reference),
            leading(&own, &reference),
            leading(&lent, &own),
            stats.scratch_loans,
            stats.scratch_moves
        );
        // Each device lends for the first prompt, and again for what the second
        // reads past the cache, if that is more than the own scratch holds.
        let devices = if placement == Placement::One { 1 } else { 2 };
        assert!(
            (devices..=2 * devices).contains(&stats.scratch_loans),
            "{placement:?}: {} loans",
            stats.scratch_loans
        );
        assert_near_the_reference_after_drift(
            &format!("{placement:?}, lent"),
            &path,
            &prompt,
            &lent,
        );
        assert_near_the_reference_after_drift(
            &format!("{placement:?}, after the loan"),
            &path,
            &prompt,
            &again,
        );
    }
}

/// Lent steps with the CPU's share of their misses give the CPU reference's first token run
/// after run (#69): a prompt read alone on lent VRAM in fresh engines, the CPU computing every
/// miss in RAM (`Serve::Cpu`) or what the costs give it (`Serve::Measured`), in every
/// placement. The prompt is one whose first token no near tie upstream decides. After
/// `prompt(300, 7)` one does: the reference's attention selection of row 175 in layer 3 has its
/// third block 0.006 ahead of the next (block scores of 21), the CPU's int8 rows tip it in some
/// runs, and from there further near ties lead to another first token (see "Two first tokens
/// after lent steps" in `docs/dev/experiments/flash-next-prompts.md`).
#[test]
fn lent_steps_with_the_cpus_share_give_the_reference_token_run_after_run() {
    if !enabled() {
        return;
    }
    const RUNS: usize = 6;
    let prompt = prompt(300, 8);
    let lending = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let want = reference_answer_at(&lending, &prompt, 1)[0];
    for placement in placements() {
        for serve in [Serve::Cpu, Serve::Measured] {
            let (mut cpu, mut loans) = (0, 0);
            for run in 0..RUNS {
                let (runtime, model) = start_near_serving(
                    &lending,
                    placement,
                    (LENT_ROWS, MAX_ROWS),
                    CacheFormat::Q8,
                    None,
                    serve,
                );
                let got = ask(&runtime, 1, &prompt, 1);
                let stats = model.take_store_stats().expect("the parts are open");
                runtime.shutdown();
                cpu += stats.cpu_experts;
                loans += stats.scratch_loans;
                assert_eq!(got[0], want, "{placement:?}, {serve:?}, run {run}");
            }
            eprintln!(
                "LENT CPU {placement:?} {serve:?}: {RUNS} runs gave the reference's first token; \
                 {cpu} experts on the CPU, {loans} loans"
            );
            assert!(loans >= RUNS as u64, "{placement:?}, {serve:?}: a prompt ran on no loan");
            if serve == Serve::Cpu {
                assert!(cpu > 0, "{placement:?}: the CPU computed no expert");
            }
        }
    }
}

/// A prompt read alone in a step wider than the parts' own scratch runs layer by layer
/// (`device/runtime/pass.rs`): every micro-batch of the parts' own rows through a layer, then
/// the layer's experts once for all rows, the rows kept on VRAM the expert slots lend. It
/// answers as the CPU reference does (the first tokens; later ones of a made-up model follow
/// near ties, which the order of the experts' sums flips) and as the same prompt read in steps
/// of the own scratch, with micro-batches in one chunk and in several.
#[test]
fn a_prompt_read_layer_by_layer_gives_the_reference_answer() {
    if !enabled() {
        return;
    }
    let prompt = prompt(400, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&path, &prompt, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        for own in [32, 16] {
            let (runtime, _) = start_passing(&path, placement, 16, 0, own);
            let steps = ask(&runtime, 1, &prompt, 16);
            runtime.shutdown();
            let (runtime, model) = start_passing(&path, placement, 16, 512, own);
            assert_eq!(runtime_rows(&model), (512, own));
            let passed = ask(&runtime, 1, &prompt, 16);
            // Asked again, the prompt comes from the cache: its last rows run as a step.
            let again = ask(&runtime, 2, &prompt, 16);
            let stats = model.take_store_stats().expect("the parts are open");
            let wide = model.wide_stats().expect("the parts are open");
            runtime.shutdown();
            eprintln!(
                "PASS {placement:?} own {own}: {} tokens as the reference's before the first \
                 difference (steps of {own} rows: {}), {} as those steps'; {} loans; {} experts \
                 missed, {} of them on the CPU",
                leading(&passed, &reference),
                leading(&steps, &reference),
                leading(&passed, &steps),
                stats.scratch_loans,
                wide.missing,
                wide.cpu_experts,
            );
            assert!(stats.scratch_loans >= 1, "{placement:?}: no pass lent VRAM");
            let what = format!("{placement:?}, own {own}");
            assert_near_the_reference_after_drift(
                &format!("{what}, passed"),
                &path,
                &prompt,
                &passed,
            );
            assert_near_the_reference_after_drift(
                &format!("{what}, after the pass"),
                &path,
                &prompt,
                &again,
            );
        }
    }
}

/// Prompts read alone on one Vulkan device (`ARES_TEST_VULKAN`), in every way CUDA's tests above
/// and below read them: in steps of the own scratch, in steps on VRAM the expert slots lend, and
/// layer by layer with micro-batches in one chunk and in several, with the misses through transit
/// and with every one of them in RAM on the CPU. The first tokens are the CPU reference's.
#[test]
fn prompts_read_on_the_many_row_kernels_give_the_reference_answer_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    prompts_on_the_many_row_kernels(std::slice::from_ref(device), Placement::One);
}

/// [`prompts_read_on_the_many_row_kernels_give_the_reference_answer_on_vulkan`] on the Vulkan
/// devices `ARES_TEST_DEVICES` names, split by layers.
#[test]
fn prompts_read_on_the_many_row_kernels_of_devices_split_by_layers_on_vulkan() {
    let Some(devices) = vulkan_split() else { return };
    prompts_on_the_many_row_kernels(&devices, Placement::Layers);
}

fn prompts_on_the_many_row_kernels(devices: &[ares_vulkan::Device], placement: Placement) {
    let devices = || devices.to_vec();
    let (warm_up, prompt) = (prompt(400, 9), prompt(400, 5));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let near = |what: &str, got: &[u32]| {
        eprintln!("VULKAN {placement:?}, {what}: {got:?}");
        assert_near_the_reference_after_drift(what, &path, &prompt, got);
    };
    let start = |pass_rows, own, serve, slot_bytes| {
        let config = RuntimeConfig::default();
        let handing = HANDING.get();
        start_serving_on(
            devices(),
            &path,
            placement,
            16,
            pass_rows,
            own,
            serve,
            slot_bytes,
            config,
            None,
            handing,
        )
    };
    // Steps of 32 rows on the loan, of eight in the part's own memory.
    let (runtime, model) = start_lending_on(devices(), &path, placement, 16, LENT_ROWS, MAX_ROWS);
    let lent = ask(&runtime, 1, &prompt, 16);
    let stats = model.take_store_stats().expect("the parts are open");
    runtime.shutdown();
    assert!(stats.scratch_loans >= 1, "no step lent VRAM");
    near("lent steps", &lent);
    for own in [32, 16] {
        let (runtime, model) = start(0, own, Serve::Measured, None);
        let steps = ask(&runtime, 1, &prompt, 16);
        let wide = model.wide_stats().expect("the parts are open");
        runtime.shutdown();
        assert!(wide.layers > 0 && wide.missing > 0, "steps of {own} rows: {wide:?}");
        near(&format!("steps of {own} rows"), &steps);
        let (runtime, model) = start(512, own, Serve::Measured, None);
        let passed = ask(&runtime, 1, &prompt, 16);
        // Asked again, the prompt comes from the cache: its last rows run as a step.
        let again = ask(&runtime, 2, &prompt, 16);
        let stats = model.take_store_stats().expect("the parts are open");
        runtime.shutdown();
        assert!(stats.scratch_loans >= 1, "no pass lent VRAM");
        near(&format!("a pass in micro-batches of {own} rows"), &passed);
        near(&format!("after a pass in micro-batches of {own} rows"), &again);
    }
    // With every page but the first in RAM the micro-batches read a copy of each layer's far
    // slots on the loan (`Part::pass_stage`), which on Vulkan come from the pool's pieces.
    let config = RuntimeConfig::default();
    let (runtime, _) =
        start_passing_near_on(devices(), &path, placement, 512, 32, Some(1), config, None);
    let far = ask(&runtime, 1, &prompt, 16);
    runtime.shutdown();
    near("a pass with K and V beyond VRAM", &far);
    let (runtime, model) = start(512, 32, Serve::Cpu, Some(16 << 20));
    // A first prompt brings experts into RAM, whose misses the CPU takes.
    let _ = ask(&runtime, 1, &warm_up, 4);
    let passed = ask(&runtime, 2, &prompt, 16);
    let wide = model.wide_stats().expect("the parts are open");
    runtime.shutdown();
    assert!(wide.cpu_experts > 0, "the CPU computed nothing");
    near("a pass whose misses the CPU computes", &passed[..1]);
}

/// A prompt read alone in a pass whose micro-batches are wider than the parts' own scratch
/// (#409): their scratch is VRAM the expert slots lend for the pass, beside the rows it keeps
/// there, and goes back when the pass has read its rows. The answer starts as the CPU
/// reference's, as the same prompt in micro-batches of the own rows does; asked again, the
/// prompt comes from the cache and its last rows run as a step of the own scratch.
#[test]
fn a_prompt_read_layer_by_layer_in_lent_micro_batches_gives_the_reference_answer() {
    if !enabled() {
        return;
    }
    let prompt = prompt(400, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&path, &prompt, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        let (own, wide) = (16, 64);
        let (runtime, model) = start_passing_wide(&path, placement, 16, 512, own, wide);
        assert_eq!(runtime_rows(&model), (512, own), "{placement:?}");
        assert_eq!(
            model.pass_micro(),
            Some(wide),
            "{placement:?}: the micro-batches run on VRAM the expert slots lend"
        );
        let passed = ask(&runtime, 1, &prompt, 16);
        // Asked again, the prompt comes from the cache: its last rows run as a step.
        let again = ask(&runtime, 2, &prompt, 16);
        assert!(
            !model.holds_loan().expect("the parts are open"),
            "{placement:?}: the pass did not give its loan back"
        );
        let stats = model.take_store_stats().expect("the parts are open");
        let wide_stats = model.wide_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "LENT MICRO {placement:?}: {} tokens as the reference's before the first difference, \
             {} loans; {} experts missed, {} of them on the CPU",
            leading(&passed, &reference),
            stats.scratch_loans,
            wide_stats.missing,
            wide_stats.cpu_experts,
        );
        assert!(stats.scratch_loans >= 1, "{placement:?}: no pass lent VRAM");
        let what = format!("{placement:?}, lent micro-batches");
        assert_near_the_reference_after_drift(&format!("{what}, passed"), &path, &prompt, &passed);
        assert_near_the_reference_after_drift(
            &format!("{what}, after the pass"),
            &path,
            &prompt,
            &again,
        );
    }
}

/// A pass of 500 or 512 rows in micro-batches wider than the parts' own 16 rows: its last
/// micro-batch is split to hold at most the own rows, whose residual is copied into the own
/// scratch for the MTP block that follows the pass. On one device the slots lend both the
/// pass's rows and the scratch of wider micro-batches; the MTP block's chains and the answer's
/// first token agree with the reference's.
#[test]
fn a_pass_in_lent_micro_batches_keeps_the_last_rows_for_the_mtp_block() {
    if !enabled() {
        return;
    }
    lent_micro_batches_keep_the_last_rows("CUDA", || open_devices(Placement::One));
}

/// [`a_pass_in_lent_micro_batches_keeps_the_last_rows_for_the_mtp_block`] on one Vulkan device
/// (`ARES_TEST_VULKAN`).
#[test]
fn a_pass_in_lent_micro_batches_keeps_the_last_rows_for_the_mtp_block_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    lent_micro_batches_keep_the_last_rows("Vulkan", || vec![device.clone()]);
}

/// The body of [`a_pass_in_lent_micro_batches_keeps_the_last_rows_for_the_mtp_block`] on the
/// device `open` gives.
fn lent_micro_batches_keep_the_last_rows<D: GpuDevice>(on: &str, open: impl Fn() -> Vec<D>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let placement = Placement::One;
    let (own, wide) = (16, 64);
    for rows in [500, 512] {
        let prompt = prompt(rows, 5);
        let (runtime, model) = start_passing_wide_on(
            open(),
            &path,
            placement,
            16,
            512,
            own,
            wide,
            true,
            Serve::Stream,
            0,
        );
        assert_eq!(runtime_rows(&model), (512, own), "{on}, {rows} rows");
        assert_eq!(
            model.pass_micro(),
            Some(wide),
            "{on}, {rows} rows: the micro-batches run on VRAM the expert slots lend"
        );
        runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
        model.take_mtp_chains();
        let answer = ask(&runtime, 1, &prompt, 40);
        let chains = model.take_mtp_chains();
        let stats = model.take_store_stats().expect("the parts are open");
        let what = format!("{on}, {rows} rows in lent micro-batches");
        assert!(stats.scratch_loans >= 1, "{what}: no pass lent VRAM");
        runtime.shutdown();
        let judged =
            chains_against_the_reference_at(&path, &draft_path(1), &chains, &prompt, &answer);
        let reference = reference_answer_at(&path, &prompt, 16);
        let leading = answer.iter().zip(&reference).take_while(|(a, b)| *a == *b).count();
        let share = agreeing(&judged);
        eprintln!(
            "LENT MTP {what}: {leading} tokens as the reference's; {} chains, first links \
             {} of {} the reference's, {} near ties, {} farther; {} wrong; {share:.3} of the \
             links agree; {} loans",
            chains.len(),
            judged.agreed[0],
            judged.compared[0],
            judged.tied[0],
            judged.far[0],
            judged.wrong.len(),
            stats.scratch_loans,
        );
        assert!(judged.compared[0] >= 20, "{what}: too few chains to compare");
        assert!(share >= 0.6, "{what}: only {share:.3} of the chains' links agree");
        assert_near_the_reference(&format!("{what}, after the pass"), &path, &prompt, &answer[..1]);
    }
}

/// A prompt read in a step on lent VRAM whose request ends with it leaves the engine idle, and
/// the slots take the VRAM back and fill it with experts: the MTP block has followed the rows
/// before that (#570), so the drafts of the conversation's next turn, whose links read the
/// block's keys and values of the prompt, are the reference's.
#[test]
fn the_mtp_block_follows_a_lent_step_before_the_engine_idles() {
    if !enabled() {
        return;
    }
    a_lent_step_is_followed_before_the_loan_goes_back("CUDA", open_devices(Placement::One));
}

/// [`the_mtp_block_follows_a_lent_step_before_the_engine_idles`] on one Vulkan device
/// (`ARES_TEST_VULKAN`).
#[test]
fn the_mtp_block_follows_a_lent_step_before_the_engine_idles_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    a_lent_step_is_followed_before_the_loan_goes_back("Vulkan", vec![device.clone()]);
}

/// The body of [`the_mtp_block_follows_a_lent_step_before_the_engine_idles`] on `devices`.
fn a_lent_step_is_followed_before_the_loan_goes_back<D: GpuDevice>(on: &str, devices: Vec<D>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let (own, wide) = (16, 128);
    let (runtime, model) = start_passing_wide_on(
        devices,
        &path,
        Placement::One,
        16,
        0,
        own,
        wide,
        true,
        Serve::Measured,
        64 << 20,
    );
    assert_eq!(runtime_rows(&model), (wide, own), "{on}: steps on VRAM the expert slots lend");
    runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
    let mut turn = prompt(250, 5);
    let said = ask(&runtime, 1, &turn, 1);
    let begun = std::time::Instant::now();
    while model.holds_loan() == Some(true) && begun.elapsed().as_secs() < 5 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(model.holds_loan(), Some(false), "{on}: the loan stayed while idle");
    std::thread::sleep(std::time::Duration::from_millis(200));
    turn.extend(said);
    turn.extend(prompt(6, 11));
    model.take_mtp_chains();
    let answer = ask(&runtime, 2, &turn, 40);
    let chains = model.take_mtp_chains();
    let restored = runtime.snapshot().expect("the runtime runs").counters.checkpoints_restored;
    let loans = model.take_store_stats().expect("the parts are open").scratch_loans;
    runtime.shutdown();
    let judged = chains_against_the_reference_at(&path, &draft_path(1), &chains, &turn, &answer);
    let share = agreeing(&judged);
    eprintln!(
        "LENT IDLE {on}: {} chains, first links {} of {} the reference's, {} near ties, {} \
         farther; {} wrong; {share:.3} of the links agree; {loans} loans, {restored} restored",
        chains.len(),
        judged.agreed[0],
        judged.compared[0],
        judged.tied[0],
        judged.far[0],
        judged.wrong.len(),
    );
    assert!(loans >= 1, "{on}: the prompt ran on no loan");
    assert!(restored >= 1, "{on}: the next turn read its prompt again");
    assert!(judged.compared[0] >= 10, "{on}: too few chains to compare");
    assert!(judged.wrong.is_empty(), "{on}: {:#?}", judged.wrong);
    assert!(share >= 0.6, "{on}: only {share:.3} of the chains' links agree");
}

/// A prompt read layer by layer on a split by layers is handed from device to device group by
/// group or read whole as the costs say, and as the options say where they say. The first pass
/// has measured nothing and reads whole, and says so; the next is decided by what the parts
/// measured of it (what their layers take, and what they waited for their experts). The options
/// force either way. Each way answers as the reference does, and the choice says what it rests
/// on.
#[test]
fn a_pass_on_a_split_by_layers_is_handed_over_as_the_costs_and_the_options_say() {
    if !enabled() || !placements().contains(&Placement::Layers) {
        return;
    }
    let (prompt, other) = (prompt(400, 5), prompt(400, 7));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let start = |handing, slot_bytes| {
        let config = RuntimeConfig::default();
        start_serving_handing(
            &path,
            Placement::Layers,
            16,
            512,
            16,
            Serve::Measured,
            slot_bytes,
            config,
            None,
            handing,
        )
    };
    // With slots for every expert and with small slots (most experts beyond VRAM).
    for slot_bytes in [None, Some(16 << 20)] {
        let (runtime, model) = start(HandOver::Measured, slot_bytes);
        assert_eq!(model.pass_hand_over(), None, "{slot_bytes:?}: chosen before a pass");
        let first = ask(&runtime, 1, &prompt, 16);
        let (groups, why) = model.pass_hand_over().expect("a pass of two groups chose");
        eprintln!("HAND-OVER {slot_bytes:?}, first pass: groups {groups}: {why}");
        assert!(!groups && why.contains("has not run a pass read whole yet"), "{groups} {why}");
        // What the layers took and waited for is measured now: the next pass is decided by the
        // numbers.
        let costs = model.pass_stage_costs().expect("the parts are open");
        assert!(costs.iter().all(|c| c.own.is_some() && c.whole_wait.is_some()), "{costs:?}");
        let _ = ask(&runtime, 2, &other, 4);
        let (groups, why) = model.pass_hand_over().expect("a pass of two groups chose");
        eprintln!("HAND-OVER {slot_bytes:?}, second pass: groups {groups}: {why}");
        runtime.shutdown();
        assert!(
            why.contains("device 0") && why.contains("wait"),
            "{slot_bytes:?}: the second pass is decided by the parts' numbers: {why}"
        );
        assert_near_the_reference_after_drift(&format!("{slot_bytes:?}"), &path, &prompt, &first);
    }

    // The options force either way.
    for (handing, want) in [(HandOver::Groups, true), (HandOver::Whole, false)] {
        let (runtime, model) = start(handing, Some(16 << 20));
        let passed = ask(&runtime, 1, &prompt, 16);
        let (groups, why) = model.pass_hand_over().expect("a pass of two groups chose");
        let costs = model.pass_stage_costs().expect("the parts are open");
        runtime.shutdown();
        assert_eq!((groups, why.as_str()), (want, "set by the options"));
        // What a part waited for experts is kept for the pass read whole and for the groups of a
        // pass handed over apart: the groups bring the experts again.
        assert!(
            costs.iter().all(|c| {
                c.own.is_some() && c.whole_wait.is_some() == !want && c.group_wait.is_some() == want
            }),
            "{costs:?}"
        );
        assert_near_the_reference_after_drift(&format!("{handing:?}"), &path, &prompt, &passed);
    }
}

/// A pass in micro-batches wider than the parts' own scratch (#409) has chunks of sixteen of
/// them, so a prompt of 480 rows in micro-batches of 24 is two chunks (384 and 96 rows) and a
/// pass of two groups, as one of the own rows' micro-batches is. The first pass of the model
/// is read whole and measured, the next is decided by what the parts measured of it, and the
/// options force either way; each answers as the reference does, and the loan is back at the
/// end. The measurement counts the groups of a quarter of that chunk or more, not of the own
/// rows'.
#[test]
fn a_pass_in_lent_micro_batches_is_handed_over_as_the_costs_and_the_options_say() {
    if !enabled() || !placements().contains(&Placement::Layers) {
        return;
    }
    let one_chunk = prompt(340, 5);
    let (prompt, other) = (prompt(480, 7), prompt(480, 9));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let (own, wide) = (16, 24);
    {
        // 340 rows are two chunks of micro-batches of the own 16 rows (256 and 84) but one of
        // the lent 24 (up to 384): no group to hand over, so no choice; the layers are measured.
        let _mode = handing_as(HandOver::Measured);
        let (runtime, model) = start_passing_wide(&path, Placement::Layers, 16, 512, own, wide);
        let _ = ask(&runtime, 1, &one_chunk, 4);
        let chose = model.pass_hand_over();
        let costs = model.pass_stage_costs().expect("the parts are open");
        runtime.shutdown();
        assert_eq!(chose, None, "a pass of one chunk at the lent width chose a hand-over");
        assert!(costs.iter().all(|c| c.own.is_some() && c.whole_wait.is_some()), "{costs:?}");
    }
    {
        let _mode = handing_as(HandOver::Measured);
        let (runtime, model) = start_passing_wide(&path, Placement::Layers, 16, 512, own, wide);
        assert_eq!(model.pass_micro(), Some(wide), "no lent micro-batches");
        let first = ask(&runtime, 1, &prompt, 8);
        let (groups, why) = model.pass_hand_over().expect("a pass of two groups chose");
        eprintln!("HAND-OVER LENT, first pass: groups {groups}: {why}");
        assert!(!groups && why.contains("has not run a pass read whole yet"), "{groups} {why}");
        let costs = model.pass_stage_costs().expect("the parts are open");
        assert!(costs.iter().all(|c| c.own.is_some() && c.whole_wait.is_some()), "{costs:?}");
        let _ = ask(&runtime, 2, &other, 4);
        let (groups, why) = model.pass_hand_over().expect("a pass of two groups chose");
        eprintln!("HAND-OVER LENT, second pass: groups {groups}: {why}");
        std::thread::sleep(Duration::from_millis(500));
        let held = model.holds_loan().expect("the parts are open");
        runtime.shutdown();
        assert!(
            why.contains("device 0") && why.contains("wait"),
            "the second pass is decided by the parts' numbers: {why}"
        );
        assert!(!held, "the loan did not go back");
        assert_near_the_reference_after_drift("lent, measured", &path, &prompt, &first);
    }
    for (handing, want) in [(HandOver::Groups, true), (HandOver::Whole, false)] {
        let _mode = handing_as(handing);
        let (runtime, model) = start_passing_wide(&path, Placement::Layers, 16, 512, own, wide);
        let passed = ask(&runtime, 1, &prompt, 8);
        let (groups, why) = model.pass_hand_over().expect("a pass of two groups chose");
        let costs = model.pass_stage_costs().expect("the parts are open");
        std::thread::sleep(Duration::from_millis(500));
        let held = model.holds_loan().expect("the parts are open");
        runtime.shutdown();
        assert_eq!((groups, why.as_str()), (want, "set by the options"));
        assert!(
            costs.iter().all(|c| {
                c.own.is_some() && c.whole_wait.is_some() == !want && c.group_wait.is_some() == want
            }),
            "{costs:?}"
        );
        assert!(!held, "{handing:?}: the loan did not go back");
        assert_near_the_reference_after_drift(
            &format!("lent, {handing:?}"),
            &path,
            &prompt,
            &passed,
        );
    }
}

/// A prompt read layer by layer measures what the layers of each part take (`hand_over.rs`), per
/// row, without a wait for experts, and what its layers waited for their experts in a pass read
/// whole: the numbers the choice of the hand-over from one part to the next rests on. Nothing is
/// measured before a pass, and a tensor split (both devices on every layer, which hands nothing
/// over) measures nothing.
#[test]
fn a_pass_measures_what_the_layers_of_each_part_take() {
    if !enabled() {
        return;
    }
    let prompt = prompt(400, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for placement in placements() {
        let measured = HandOver::Measured;
        let (runtime, model) = start_serving_handing(
            &path,
            placement,
            16,
            512,
            16,
            Serve::Measured,
            None,
            RuntimeConfig::default(),
            None,
            measured,
        );
        let before = model.pass_stage_costs().expect("the parts are open");
        assert!(
            before.iter().all(|c| *c == StageReport::default()),
            "{placement:?}: measured before a pass"
        );
        let _ = ask(&runtime, 1, &prompt, 4);
        let after = model.pass_stage_costs().expect("the parts are open");
        runtime.shutdown();
        eprintln!("STAGE {placement:?}: {after:?}");
        for (part, report) in after.iter().enumerate() {
            let StageReport { own, whole_wait: wait, group_wait: group } = report;
            match placement {
                Placement::Shared => {
                    assert_eq!((*own, *wait), (None, None), "part {part} hands nothing over");
                    assert_eq!(*group, None, "part {part} hands nothing over");
                }
                _ => {
                    assert!(own.is_some_and(|ns| ns > 0.0), "{placement:?}: part {part}: {own:?}");
                    assert!(wait.is_some(), "{placement:?}: part {part} read whole: {wait:?}");
                    assert!(group.is_none(), "{placement:?}: part {part} read whole: {group:?}");
                }
            }
        }
    }
}

/// A prompt read layer by layer (a pass) with the K and V of the pages beyond the first in
/// page-locked host memory (`blocks/far.rs`): every micro-batch's attention reads a copy of
/// the layer's far slots in the pass's loan, which it brings up to date behind its own append
/// (`Part::pass_stage`). The answer starts as the CPU reference's, as the same pass's with
/// every page in VRAM does, in micro-batches of one chunk and of several, in every placement;
/// asked again, the prompt comes from the cache and its last rows, a step of their own, read
/// the far pool in place.
fn a_prompt_read_layer_by_layer_reads_k_and_v_beyond_vram_from_a_copy_as_set() {
    if !enabled() {
        return;
    }
    let prompt = prompt(400, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&path, &prompt, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        for own in [32, 16] {
            let mut answers = Vec::new();
            for near in [None, Some(1)] {
                let (runtime, model) = start_passing_near(&path, placement, 512, own, near);
                assert_eq!(runtime_rows(&model), (512, own));
                let passed = ask(&runtime, 1, &prompt, 16);
                let again = ask(&runtime, 2, &prompt, 16);
                let stats = model.take_store_stats().expect("the parts are open");
                runtime.shutdown();
                assert!(stats.scratch_loans >= 1, "{placement:?}: no pass lent VRAM");
                answers.push((passed, again));
            }
            let ((vram, _), (far, again)) = (&answers[0], &answers[1]);
            eprintln!(
                "FAR PASS {placement:?} own {own}: {} tokens as the reference's (every page in \
                 VRAM: {}), {} as with every page in VRAM; again from the cache {}",
                leading(far, &reference),
                leading(vram, &reference),
                leading(far, vram),
                leading(again, &reference),
            );
            let what = format!("{placement:?}, own {own}");
            assert_near_the_reference_after_drift(&format!("{what}, far"), &path, &prompt, far);
            assert_near_the_reference_after_drift(
                &format!("{what}, from the cache"),
                &path,
                &prompt,
                again,
            );
        }
    }
}

/// The test above with the passes handed over in groups, and with each device reading all the
/// rows in turn (what the first pass after a load, and every pass where groups lose, does).
#[test]
fn a_prompt_read_layer_by_layer_reads_k_and_v_beyond_vram_from_a_copy() {
    for handing in [HandOver::Groups, HandOver::Whole] {
        let _mode = handing_as(handing);
        eprintln!("HAND-OVER {handing:?}");
        a_prompt_read_layer_by_layer_reads_k_and_v_beyond_vram_from_a_copy_as_set();
    }
}

/// A short turn after a history whose K and V lie in host memory (#195): its prompt step of the
/// own rows runs as a pass of one micro-batch, which reads each layer's far cells from a copy on
/// its loan and not over the link; it answers as the reference and as with every page in VRAM,
/// in every placement.
#[test]
fn a_short_turn_after_a_history_beyond_vram_reads_it_from_a_copy() {
    if !enabled() {
        return;
    }
    let history = prompt(400, 5);
    let turn: Vec<u32> = history.iter().copied().chain(prompt(40, 17)).collect();
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        let mut answers = Vec::new();
        for near in [None, Some(1)] {
            let (runtime, model) = start_passing_near(&path, placement, 512, 64, near);
            let _ = ask(&runtime, 1, &history, 4);
            let before = model.passes().expect("the parts are open");
            let got = ask(&runtime, 2, &turn, 16);
            let passes = model.passes().expect("the parts are open") - before;
            runtime.shutdown();
            answers.push((got, passes));
        }
        // With the far pages in host memory the turn's step of its own rows is a pass of one
        // micro-batch more, with a copy of the far K and V on its loan; with every page in VRAM
        // it runs on the own scratch. (The history's pass is counted as the turn begins.)
        assert_eq!(answers[1].1, answers[0].1 + 1, "{placement:?}: {answers:?}");
        let answers: Vec<Vec<u32>> = answers.into_iter().map(|(got, _)| got).collect();
        eprintln!(
            "SHORT TURN {placement:?}: {} of {} tokens as with every page in VRAM",
            leading(&answers[1], &answers[0]),
            answers[0].len()
        );
        assert_near_the_reference_after_drift(
            &format!("{placement:?}, a short turn after far pages"),
            &path,
            &turn,
            &answers[1],
        );
    }
}

/// A request that starts on a page beyond VRAM: the prompt cache holds the pages of a prompt
/// of three pages, so the next request's sequence begins on the pool's lowest free page, which
/// is far when only the first page is near; and one that shares the first 50 cells of that
/// prompt, whose first page the cache copies into a far page. Their answers are the ones they
/// give with every page in VRAM, in every placement.
#[test]
fn a_sequence_that_starts_beyond_vram_answers_as_in_vram() {
    if !enabled() {
        return;
    }
    let (first, next) = (prompt(300, 7), prompt(40, 11));
    let shared: Vec<u32> = first[..50].iter().copied().chain(prompt(30, 13)).collect();
    for placement in placements() {
        let mut answers = Vec::new();
        for near in [None, Some(1)] {
            let (runtime, model) = start_passing_near(&gguf_path(1), placement, 0, MAX_ROWS, near);
            let _ = ask(&runtime, 1, &first, 8);
            let exact = fill_every_slot(&model);
            let mut got = ask(&runtime, 2, &next, 16);
            got.extend(ask(&runtime, 3, &shared, 16));
            runtime.shutdown();
            answers.push((got, exact));
        }
        let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        eprintln!(
            "FAR START {placement:?}: {} of {} tokens as with every page in VRAM",
            leading(&answers[1].0, &answers[0].0),
            answers[0].0.len()
        );
        if answers.iter().all(|(_, exact)| *exact) {
            assert_eq!(answers[1].0, answers[0].0, "{placement:?}");
        } else {
            assert!(leading(&answers[1].0, &answers[0].0) >= 2, "{placement:?}");
        }
    }
}

/// [`a_sequence_that_starts_beyond_vram_answers_as_in_vram`] on one Vulkan device
/// (`ARES_TEST_VULKAN`): a sequence that begins on a far page, and the cache's copy of a page
/// into a far page, which on Vulkan goes to the piece's own address (`ares_gpu::FarTable::slot`).
#[test]
fn a_sequence_that_starts_beyond_vram_answers_as_in_vram_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let (first, next) = (prompt(300, 7), prompt(40, 11));
    let shared: Vec<u32> = first[..50].iter().copied().chain(prompt(30, 13)).collect();
    let mut answers = Vec::new();
    for near in [None, Some(1)] {
        let (runtime, model) = start_passing_near_on(
            vec![device.clone()],
            &gguf_path(1),
            Placement::One,
            0,
            MAX_ROWS,
            near,
            RuntimeConfig::default(),
            None,
        );
        let _ = ask(&runtime, 1, &first, 8);
        assert!(fill_every_slot(&model), "every expert has a slot on one device");
        let mut got = ask(&runtime, 2, &next, 16);
        got.extend(ask(&runtime, 3, &shared, 16));
        runtime.shutdown();
        answers.push(got);
    }
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    eprintln!(
        "FAR START on Vulkan: {} of {} tokens as with every page in VRAM",
        leading(&answers[1], &answers[0]),
        answers[0].len()
    );
    assert_eq!(answers[1], answers[0]);
}

/// A turn whose far pages lie behind a gap: a long request that kept nothing had the first pages
/// of the pool, so the conversation beside it has later ones, and when the long one has ended no
/// page of the first pieces of the far pool is in use and they are given back. The turn's prompt
/// step on lent VRAM copies the far slots its sequence names, not those before them. Until
/// 2026-12-25 it copied all of them, and on Vulkan, where a piece that is given back has no
/// address, the engine failed ("6684672 bytes at 0x0 are not inside one live buffer").
///
/// The two answers are the same. On CUDA (`near_ties`) they may part where both are near ties of
/// the reference: which rows of the long request share the steps of the others goes by the time,
/// and with it, most likely, whether those run on the many-row kernels. Of twelve prompts two part
/// on the RTX 4070, and with other kernels of the mixers two again, one of them another
/// (2026-12-26); the reference judged all of them near ties. On Vulkan none parted, and the
/// allowance would hide a fault there: with the far slot behind the gap zeroed the answers part,
/// and both pass for near ties (2026-12-27, RTX 4070).
fn a_turn_behind_a_gap<D: GpuDevice>(
    open: impl Fn() -> Vec<D>,
    placement: Placement,
    near_ties: bool,
) where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let (long, first) = (prompt(440, 3), prompt(200, 5));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let mut answers = Vec::new();
    for near in [None, Some(1)] {
        let config = RuntimeConfig::default();
        let (runtime, model) =
            start_passing_near_on(open(), &path, placement, 512, 64, near, config, None);
        warm(&model);
        let words: Vec<String> = long.iter().map(|t| format!("t{t}")).collect();
        let (tx, ended) = mpsc::channel();
        let (began, begun) = mpsc::channel();
        let sink = EventSink::new(move |event| {
            match event {
                Event::Text(_) => drop(began.send(())),
                Event::Done { .. } => drop(tx.send(Ok(()))),
                Event::Error(error) => drop(tx.send(Err(error.to_string()))),
                _ => {}
            }
            true
        });
        let request = GenerateRequest {
            lora: None,
            model: "made".into(),
            prompt: Prompt::Text(words.join(" ")),
            sampling: Sampling { temperature: Some(0.0), ..Sampling::default() },
            max_tokens: Some(60),
            stop: Vec::new(),
            draft: false,
            cache: false,
            structure: None,
            priority: 0,
            id: RequestId(1),
        };
        runtime.submit(request, sink).unwrap();
        begun.recv_timeout(Duration::from_secs(300)).expect("the long one writes");
        let mut got = ask(&runtime, 2, &first, 8);
        ended.recv_timeout(Duration::from_secs(300)).expect("it ends").unwrap();
        let mut turn = first.clone();
        turn.extend_from_slice(&got);
        turn.extend(prompt(40, 17));
        got.extend(ask(&runtime, 3, &turn, 16));
        runtime.shutdown();
        answers.push((got, turn));
    }
    if !near_ties {
        assert_eq!(answers[1].0, answers[0].0, "{placement:?}: behind a gap, and in VRAM");
    } else if answers[1].0 != answers[0].0 {
        for (k, (got, turn)) in ["in VRAM", "behind a gap"].iter().zip(&answers) {
            let what = format!("{placement:?}, {k}");
            assert_near_the_reference_after_drift(&what, &path, &first, &got[..8]);
            assert_near_the_reference_after_drift(&what, &path, turn, &got[8..]);
        }
    }
}

#[test]
fn a_turn_behind_a_gap_in_the_far_pool_answers_as_in_vram() {
    if !enabled() {
        return;
    }
    for placement in placements() {
        a_turn_behind_a_gap(|| open_devices(placement), placement, true);
    }
}

/// The same on one Vulkan device (`ARES_TEST_VULKAN`).
#[test]
fn a_turn_behind_a_gap_in_the_far_pool_answers_as_in_vram_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    a_turn_behind_a_gap(|| vec![device.clone()], Placement::One, false);
}

/// [`start_passing`] on 16 pages with the K and V of the pages from `near` on in host memory.
fn start_passing_near(
    path: &std::path::Path,
    placement: Placement,
    pass_rows: u32,
    own: u32,
    near: Option<u32>,
) -> (Runtime, Arc<Mixture>) {
    start_passing_near_with(path, placement, pass_rows, own, near, RuntimeConfig::default(), None)
}

/// [`start_passing_near`] with the runtime's settings `config` (its pages, cells per page and
/// slots are the test's) and a part held back with `lag` ([`WorkerLag`]).
fn start_passing_near_with(
    path: &std::path::Path,
    placement: Placement,
    pass_rows: u32,
    own: u32,
    near: Option<u32>,
    config: RuntimeConfig,
    lag: Option<WorkerLag>,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    start_passing_near_on(devices, path, placement, pass_rows, own, near, config, lag)
}

/// [`start_passing_near_with`] on `devices` of any backend, the ones `placement` names.
#[allow(clippy::too_many_arguments)]
fn start_passing_near_on<D: GpuDevice>(
    devices: Vec<D>,
    path: &std::path::Path,
    placement: Placement,
    pass_rows: u32,
    own: u32,
    near: Option<u32>,
    config: RuntimeConfig,
    lag: Option<WorkerLag>,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let pages = 16;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, own);
    opts.pass_rows = pass_rows;
    opts.serve = Serve::Measured;
    opts.part.near_pages = near;
    opts.worker_lag = lag;
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config = RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..config };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    // Room for the tier of experts and the K and V beyond VRAM next to what the
    // executor needs.
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// The image of [`pictured`]: `IMAGE.0` rows across and `IMAGE.1` down, its cells the
/// n-gram block's image token.
const IMAGE: (u32, u32) = (8, 5);
const PAD: u32 = 9;

/// The image the word `img` stands for.
fn image() -> Arc<ImageInput> {
    let (nx, ny) = IMAGE;
    Arc::new(ImageInput {
        name: [7; 32],
        width: nx * 32,
        height: ny * 32,
        pixels: ares_runtime::Pixels::Bytes(Vec::new()),
        nx,
        ny,
        breaks: false,
        positions: ares_runtime::ImagePositions::Grid,
    })
}

/// The made-up model with images: the word `img` of a prompt is an image of [`IMAGE`]'s
/// rows, which the tower of its first device part gives from `rows` (made up, as a
/// projector would compute them).
fn pictured(inner: &Arc<Mixture>, width: u32, rows: Arc<Vec<f32>>) -> Wrapped {
    let part = inner.clone();
    made(inner, Cache::On)
        .encode(|prompt| {
            let Prompt::Text(text) = prompt else {
                return Err(EngineError::Unsupported(
                    "the made-up model has no chat template".into(),
                ));
            };
            let mut out = EncodedPrompt::default();
            for word in text.split_whitespace() {
                if word == "img" {
                    let first = out.tokens.len() as u32;
                    out.images.push(ImageSpan { first, image: image() });
                    out.tokens.extend(std::iter::repeat_n(PAD, (IMAGE.0 * IMAGE.1) as usize));
                } else {
                    out.tokens.extend(words(&Prompt::Text(word.into()))?);
                }
            }
            Ok(out)
        })
        .vision(Vision { width, max_rows: 64, device: 0, units: 1 })
        .open(move |cx| {
            let rows = Some(rows.clone());
            Ok(Box::new(Watched { part: part.open(cx)?, rows, seen: None }))
        })
}

/// A device part of the model's that a test looks into: with `rows`, a tower that gives those
/// made-up rows ([`pictured`]); with `seen`, the rows of each step and how far the step said it
/// had got when the part's enqueue came back (`StepContext::share`, as the runtime encodes it).
struct Watched {
    part: Box<dyn DeviceModel>,
    rows: Option<Arc<Vec<f32>>>,
    seen: Option<Seen>,
}

/// Per step its rows and its share when the part's enqueue came back.
type Seen = Arc<Mutex<Vec<(u32, u32)>>>;

impl DeviceModel for Watched {
    fn logits_per_row(&self) -> u32 {
        self.part.logits_per_row()
    }
    fn enqueue(&mut self, step: &StepContext<'_>) -> Result<Option<Logits>, ModelError> {
        let out = self.part.enqueue(step);
        if let Some(seen) = &self.seen {
            let share = step.share.load(std::sync::atomic::Ordering::Relaxed);
            seen.lock().unwrap().push((step.record.rows(), share));
        }
        out
    }
    fn wait(&mut self, end: &ares_cuda::Event) -> Result<(), ModelError> {
        self.part.wait(end)
    }
    fn picked(&mut self, picks: &[Pick]) {
        self.part.picked(picks)
    }
    fn logit_tokens(&self) -> ares_cuda::DevicePtr {
        self.part.logit_tokens()
    }
    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.part.model_drafts()
    }
    fn transfer(
        &mut self,
        cx: &TransferContext<'_>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        self.part.transfer(cx, item)
    }
    fn tower(&mut self, stream: &ares_cuda::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        let Some(rows) = &self.rows else { return self.part.tower(stream, job) };
        job.rows = rows.to_vec();
        job.ms = 0.1;
        Ok(())
    }
    fn model_draft_ms(&mut self) -> f64 {
        self.part.model_draft_ms()
    }
    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        self.part.model_draft_probs(out)
    }
    fn rows_not_exact(&mut self, out: &mut Vec<u32>) {
        self.part.rows_not_exact(out)
    }
    fn paused(&self) -> bool {
        self.part.paused()
    }
    fn step_failed(&mut self, stream: &ares_cuda::Stream) {
        self.part.step_failed(stream)
    }
}

/// A step wider than the decode kernels that is not read layer by layer says how far it has
/// got as the host goes through its layers (#86): when a part's enqueue comes back its
/// layers are through the host, so on one device such a step has said all of it, and under a
/// split the device with the last layers has; a step of a few rows says nothing.
#[test]
fn a_wide_step_that_is_no_pass_says_how_far_it_has_got() {
    if !enabled() {
        return;
    }
    let path = gguf_path(1);
    let n_layer = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap().n_layer;
    let full = ares_runtime::share_of(1, 1);
    for placement in placements() {
        let devices = open_devices(placement);
        // Steps of up to 32 rows, none read layer by layer.
        let mut opts = options(placement, n_layer, 16, MAX_ROWS, 32);
        opts.pass_rows = 0;
        let gguf = Gguf::open(&path).unwrap();
        let inner = Arc::new(
            Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap(),
        );
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (part, kept) = (inner.clone(), seen.clone());
        let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::Off).open(move |cx| {
            Ok(Box::new(Watched { part: part.open(cx)?, rows: None, seen: Some(kept.clone()) }))
        }));
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            ..RuntimeConfig::default()
        };
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        let answer = ask(&runtime, 1, &prompt(30, 5), 4);
        runtime.shutdown();
        assert_eq!(answer.len(), 4, "{placement:?}");
        let seen = seen.lock().unwrap().clone();
        let wide: Vec<u32> = seen.iter().filter(|(rows, _)| *rows > 8).map(|s| s.1).collect();
        let narrow: Vec<u32> =
            seen.iter().filter(|(rows, _)| (1..=8).contains(rows)).map(|s| s.1).collect();
        eprintln!("{placement:?}: wide steps' shares {wide:?}, narrow steps' {narrow:?}");
        assert!(!wide.is_empty(), "{placement:?}: no step of more than 8 rows: {seen:?}");
        assert!(wide.iter().all(|s| *s > 0), "{placement:?}: a wide step said nothing: {seen:?}");
        assert_eq!(wide.iter().max(), Some(&full), "{placement:?}: {seen:?}");
        assert!(narrow.iter().all(|s| *s == 0), "{placement:?}: a narrow step said: {seen:?}");
    }
}

/// The greedy tokens of the CPU reference after `prompt`, whose rows `inputs.rows` are an
/// image's at the rotary positions `spans` gives every cell.
fn reference_answer_with(
    path: &std::path::Path,
    prompt: &[u32],
    rows: &[(usize, Vec<f32>)],
    spans: Option<&Spans>,
    n: usize,
) -> Vec<u32> {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut state = SequenceState::new(&c);
    let arg_max = |row: &[f32]| {
        row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
    };
    let rotary = |cells: std::ops::Range<usize>| {
        spans.map(|s| cells.map(|cell| s.rotary(cell as u32).map(|p| p as usize)).collect())
    };
    let inputs = Inputs { rows: rows.to_vec(), rotary: rotary(0..prompt.len()) };
    let mut window = reference.window_with(&state, prompt, &inputs, LogitRows::All).unwrap();
    reference.commit(&mut state, &window, prompt.len()).unwrap();
    let mut answer = vec![arg_max(window.logits_of(prompt.len() - 1).unwrap())];
    while answer.len() < n {
        let token = [answer[answer.len() - 1]];
        let cell = state.position();
        let one = Inputs { rows: Vec::new(), rotary: rotary(cell..cell + 1) };
        window = reference.window_with(&state, &token, &one, LogitRows::Last).unwrap();
        reference.commit(&mut state, &window, 1).unwrap();
        answer.push(arg_max(window.logits_of(0).unwrap()));
    }
    answer
}

/// A prompt with an image read layer by layer: the micro-batches that hold the image's cells
/// take the rows the runtime staged (the made-up tower's) over their gathered rows, and every
/// row its rotary position (the image's rows `(p, p + j / nx, p + j % nx)`, the text after it
/// `max(nx, ny)` on). It answers as the CPU reference given the same rows and positions does,
/// and as the same prompt read in steps of the own scratch; asked again, it comes from the
/// cache with the image's cells replayed from the store's rows.
#[test]
fn a_prompt_with_an_image_read_layer_by_layer_gives_the_reference_answer() {
    if !enabled() {
        return;
    }
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let (nx, ny) = IMAGE;
    let (first, image_rows) = (150usize, (nx * ny) as usize);
    let text = prompt(360, 7);
    let mut tokens = text[..first].to_vec();
    tokens.extend(std::iter::repeat_n(PAD, image_rows));
    tokens.extend_from_slice(&text[first..]);
    let words: Vec<String> = text.iter().map(|t| format!("t{t}")).collect();
    let words = format!("{} img {}", words[..first].join(" "), words[first..].join(" "));
    // The image's rows: two token embeddings mixed, so that their size is a token's.
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let embedding = |t: u32| {
        let mut row = vec![0.0f32; c.n_embd];
        w.token_embd.decode_row(t as usize, &mut row);
        row
    };
    let rows: Vec<(usize, Vec<f32>)> = (0..image_rows as u32)
        .map(|j| {
            let (a, b) = (embedding(10 + 3 * j % 80), embedding(12 + 7 * j % 78));
            (first + j as usize, a.iter().zip(&b).map(|(x, y)| 0.7 * x + 0.9 * y).collect())
        })
        .collect();
    let tower_rows = Arc::new(rows.iter().flat_map(|(_, r)| r.iter().copied()).collect::<Vec<_>>());
    let width = c.n_embd as u32;
    drop(w);
    let spans = Spans::new(vec![ImageSpan { first: first as u32, image: image() }]);
    let reference = reference_answer_with(&path, &tokens, &rows, Some(&spans), 16);
    // What the test tells apart: the pad token's embedding at the image's cells, and the
    // image's rows at their cells.
    let plain = reference_answer_with(&path, &tokens, &[], None, 16);
    let at_cells = reference_answer_with(&path, &tokens, &rows, None, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    eprintln!(
        "IMAGE reference {reference:?}; without the rows {} tokens alike, without the \
         positions {}",
        leading(&plain, &reference),
        leading(&at_cells, &reference)
    );
    assert!(leading(&plain, &reference) < 2, "the image's rows should matter");
    let start = |placement: Placement, pass_rows: u32, own: u32| {
        let devices = open_devices(placement);
        let mut opts = options(placement, c.n_layer, 16, MAX_ROWS, own);
        opts.pass_rows = pass_rows;
        opts.serve = Serve::Measured;
        let gguf = Gguf::open(&path).unwrap();
        let inner = Arc::new(
            Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap(),
        );
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            ..RuntimeConfig::default()
        };
        let model: Arc<dyn Model> = Arc::new(pictured(&inner, width, tower_rows.clone()));
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
    };
    let ask_words = |runtime: &Runtime, id: u64| {
        let rx = submit_text(runtime, id, words.clone(), 16);
        rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
    };
    for placement in placements() {
        for own in [32, 16] {
            let (runtime, _) = start(placement, 0, own);
            let steps = ask_words(&runtime, 1);
            runtime.shutdown();
            let (runtime, model) = start(placement, 512, own);
            let passed = ask_words(&runtime, 1);
            let again = ask_words(&runtime, 2);
            let stats = model.take_store_stats().expect("the parts are open");
            runtime.shutdown();
            eprintln!(
                "IMAGE PASS {placement:?} own {own}: {} tokens as the reference's (steps of \
                 {own} rows: {}), {} as those steps'; again from the cache {}; {} loans",
                leading(&passed, &reference),
                leading(&steps, &reference),
                leading(&passed, &steps),
                leading(&again, &reference),
                stats.scratch_loans,
            );
            assert!(stats.scratch_loans >= 1, "{placement:?}: no pass lent VRAM");
            assert!(
                leading(&passed, &reference) >= 2,
                "{placement:?}: {passed:?} against {reference:?}"
            );
            assert!(leading(&steps, &reference) >= 2, "{placement:?}: {steps:?} in steps");
            assert!(leading(&again, &reference) >= 2, "{placement:?}: {again:?} from the cache");
        }
    }
}

/// A request that comes while a long prompt is read layer by layer gets its first token
/// before that prompt's: the pass pauses between two micro-batches when the engine is asked
/// something, the new request's prompt runs, and the pass goes on where it stopped. Both
/// answer as they do alone.
fn a_request_cuts_in_between_the_pieces_of_a_long_prompt_as_set() {
    if !enabled() {
        return;
    }
    let long = prompt(480, 7);
    let short = prompt(12, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let short_reference = reference_answer_at(&path, &short, 8);
    let long_reference = reference_answer_at(&path, &long, 8);
    for placement in placements() {
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let long_alone = ask(&runtime, 1, &long, 8);
        let short_alone = ask(&runtime, 2, &short, 8);
        runtime.shutdown();
        // The same prompt in steps of the own scratch, which in this placement may part
        // from the reference at a near tie.
        let (runtime, _) = start_passing(&path, placement, 16, 0, 16);
        let long_steps = ask(&runtime, 1, &long, 8);
        runtime.shutdown();
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let begun = std::time::Instant::now();
        let (long_rx, long_first) = submit_timed(&runtime, 3, &long, 8);
        std::thread::sleep(Duration::from_millis(5));
        let asked = begun.elapsed();
        let (short_rx, short_first) = submit_timed(&runtime, 4, &short, 8);
        let short_got = short_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
        let long_got = long_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
        let paused = runtime.snapshot().expect("the runtime is running").counters.steps_paused;
        runtime.shutdown();
        let (short_at, long_at) =
            (short_first.lock().unwrap().unwrap(), long_first.lock().unwrap().unwrap());
        eprintln!(
            "CUT {placement:?}: short asked after {asked:?}, its first token after {:?}; the long \
             prompt's after {:?}; {paused} steps paused",
            short_at.duration_since(begun),
            long_at.duration_since(begun),
        );
        eprintln!(
            "CUT {placement:?}: short {short_got:?} (alone {short_alone:?}, reference \
             {short_reference:?}); long {long_got:?} (alone {long_alone:?}, reference \
             {long_reference:?}, in steps {long_steps:?})"
        );
        assert!(paused >= 1, "{placement:?}: the long prompt's pass never paused");
        assert!(short_at < long_at, "{placement:?}: the short request waited for the long one");
        assert_near_the_reference(&format!("{placement:?}, short"), &path, &short, &short_got);
        assert_near_the_reference(&format!("{placement:?}, long"), &path, &long, &long_got);
    }
}

/// The test above with the passes handed over in groups, and with each device reading all the
/// rows in turn (what the first pass after a load, and every pass where groups lose, does).
#[test]
fn a_request_cuts_in_between_the_pieces_of_a_long_prompt() {
    for handing in [HandOver::Groups, HandOver::Whole] {
        let _mode = handing_as(handing);
        eprintln!("HAND-OVER {handing:?}");
        a_request_cuts_in_between_the_pieces_of_a_long_prompt_as_set();
    }
}

/// A request that comes while a long prompt is read layer by layer in micro-batches on lent
/// scratch (#409): the pass pauses between two micro-batches, whose lent scratch is laid out
/// anew (`Part::pass_pause`, `pass_resume`), the short request's step runs on the own scratch,
/// and the pass goes on where it stopped and finds its loan. Both answer as they do alone, and
/// the loan is back at the end.
#[test]
fn a_request_cuts_in_between_the_lent_micro_batches_of_a_long_prompt() {
    if !enabled() {
        return;
    }
    for placement in placements() {
        a_request_cuts_in(&format!("{placement:?}"), placement, 64, || open_devices(placement));
    }
}

/// [`a_request_cuts_in_between_the_pieces_of_a_long_prompt`] and
/// [`a_request_cuts_in_between_the_lent_micro_batches_of_a_long_prompt`] on one Vulkan device
/// (`ARES_TEST_VULKAN`), whose one queue runs the pass, the experts' uploads and the short
/// request's steps in the order they are submitted.
#[test]
fn a_request_cuts_in_between_the_pieces_of_a_long_prompt_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    for wide in [16, 64] {
        let what = format!("Vulkan, micro-batches of {wide}");
        a_request_cuts_in(&what, Placement::One, wide, || vec![device.clone()]);
    }
}

/// [`a_request_cuts_in_between_the_pieces_of_a_long_prompt_on_vulkan`] on the Vulkan devices
/// `ARES_TEST_DEVICES` names, split by layers, the pass handed over in groups and read whole.
#[test]
fn a_request_cuts_in_between_the_pieces_of_a_long_prompt_on_vulkan_devices_split_by_layers() {
    let Some(devices) = vulkan_split() else { return };
    for handing in [HandOver::Groups, HandOver::Whole] {
        let _mode = handing_as(handing);
        for wide in [16, 64] {
            let what = format!("Vulkan, split by layers, {handing:?}, micro-batches of {wide}");
            a_request_cuts_in(&what, Placement::Layers, wide, || devices.clone());
        }
    }
}

/// The Vulkan devices `ARES_TEST_DEVICES` names for a split by layers, if they are two or more
/// that can share a RAM tier.
fn vulkan_split() -> Option<Vec<ares_vulkan::Device>> {
    let devices = common::gpu::vulkan_list().filter(|d| d.len() >= 2)?;
    if devices.iter().any(|d| !d.imports_host_pages()) {
        eprintln!("skipped: a device takes no host pages, so no RAM tier serves several (#438)");
        return None;
    }
    Some(devices)
}

/// A long prompt is read in a pass in micro-batches of `wide` rows (on lent scratch when they are
/// wider than the own 16) by a model on the devices `open` gives, and a short request comes 5 ms
/// later: the pass pauses for it, both answer as the reference does, and the loan is back at the
/// end.
fn a_request_cuts_in<D: GpuDevice>(
    what: &str,
    placement: Placement,
    wide: u32,
    open: impl Fn() -> Vec<D>,
) where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let long = prompt(480, 7);
    let short = prompt(12, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let own = 16;
    let start = || {
        let (runtime, model) = start_passing_wide_on(
            open(),
            &path,
            placement,
            16,
            512,
            own,
            wide,
            false,
            Serve::Measured,
            0,
        );
        assert_eq!(model.pass_micro(), Some(wide), "{what}: the rows of a micro-batch");
        (runtime, model)
    };
    let (runtime, _) = start();
    let long_alone = ask(&runtime, 1, &long, 8);
    let short_alone = ask(&runtime, 2, &short, 8);
    runtime.shutdown();
    let (runtime, model) = start();
    let begun = std::time::Instant::now();
    let (long_rx, long_first) = submit_timed(&runtime, 3, &long, 8);
    std::thread::sleep(Duration::from_millis(5));
    let (short_rx, short_first) = submit_timed(&runtime, 4, &short, 8);
    let short_got = short_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
    let long_got = long_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
    let paused = runtime.snapshot().expect("the runtime is running").counters.steps_paused;
    // The loan goes back when the engine idles.
    std::thread::sleep(Duration::from_millis(500));
    let held = model.holds_loan().expect("the parts are open");
    runtime.shutdown();
    let (short_at, long_at) =
        (short_first.lock().unwrap().unwrap(), long_first.lock().unwrap().unwrap());
    eprintln!(
        "CUT {what}: short's first token after {:?}, the long prompt's after {:?}; {paused} steps \
         paused; short {short_got:?} (alone {short_alone:?}); long {long_got:?} (alone \
         {long_alone:?})",
        short_at.duration_since(begun),
        long_at.duration_since(begun),
    );
    assert!(paused >= 1, "{what}: the long prompt's pass never paused");
    assert!(short_at < long_at, "{what}: the short request waited for the long one");
    assert!(!held, "{what}: the loan did not go back");
    assert_near_the_reference(&format!("{what}, short"), &path, &short, &short_got);
    assert_near_the_reference(&format!("{what}, long"), &path, &long, &long_got);
}

/// Three passes one after the other on a model that lends the scratch of wider micro-batches
/// (#409): one longer than the lent width (which takes the scratch), one shorter (which runs
/// in micro-batches of the own rows and borrows none), one longer again (which lends anew).
/// Each is a pass of its own, answers as the reference does, and the loan is back at the end.
#[test]
fn passes_of_lent_and_own_width_follow_one_another() {
    if !enabled() {
        return;
    }
    let (wide_a, narrow, wide_b) = (prompt(480, 11), prompt(40, 12), prompt(470, 13));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let (own, wide) = (16, 64);
    for placement in placements() {
        let (runtime, model) = start_passing_wide(&path, placement, 16, 512, own, wide);
        assert_eq!(model.pass_micro(), Some(wide), "{placement:?}: no lent micro-batches");
        let before = model.passes().expect("the parts are open");
        let answers: Vec<Vec<u32>> = [&wide_a, &narrow, &wide_b]
            .iter()
            .enumerate()
            .map(|(i, p)| ask(&runtime, 1 + i as u64, p, 8))
            .collect();
        let passes = model.passes().expect("the parts are open") - before;
        std::thread::sleep(Duration::from_millis(500));
        let held = model.holds_loan().expect("the parts are open");
        runtime.shutdown();
        eprintln!("LENT THEN OWN {placement:?}: {passes} passes; {answers:?}");
        assert_eq!(passes, 3, "{placement:?}: each prompt is a pass of its own");
        assert!(!held, "{placement:?}: the loan did not go back");
        for (i, (p, got)) in [&wide_a, &narrow, &wide_b].iter().zip(&answers).enumerate() {
            assert_near_the_reference(&format!("{placement:?}, prompt {i}"), &path, p, got);
        }
    }
}

/// A pass no longer than the width the slots could lend for the scratch of wider micro-batches
/// runs in micro-batches of the own rows (`Flow::lend` then lays out and keeps nothing for the
/// wider scratch, #409 review): the model reports the own rows as its micro-batch width, the
/// loan goes back, and the pass answers as the reference does. What `lend` no longer keeps (the
/// slots of a scratch nothing runs on) is not visible in this made-up model's slot counts; the
/// load log's slots per card at `-b N -ub N` show it on the 35B (stage 3, T4).
#[test]
fn a_pass_no_longer_than_the_lent_width_keeps_no_scratch_for_it() {
    if !enabled() {
        return;
    }
    let prompt = prompt(400, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let (own, wide) = (16, 64);
    for placement in placements() {
        // The pass's rows are the lent width: no pass is longer than it.
        let (runtime, model) = start_passing_wide(&path, placement, 16, wide, own, wide);
        assert_eq!(model.pass_micro(), Some(own), "{placement:?}: the width kept for a pass");
        let got = ask(&runtime, 1, &prompt, 8);
        std::thread::sleep(Duration::from_millis(500));
        let held = model.holds_loan().expect("the parts are open");
        runtime.shutdown();
        assert!(!held, "{placement:?}: the loan did not go back");
        assert_near_the_reference_after_drift(&format!("{placement:?}"), &path, &prompt, &got);
    }
}

/// A DFlash drafter reads taps of a step's rows, so a model placed for prompts read
/// layer by layer (its slot plan sized for passes) refuses it by name, instead of opening
/// frames larger than the placement counted (#409 review).
#[test]
fn a_dflash_drafter_is_refused_by_a_model_placed_for_passes() {
    if !enabled() {
        return;
    }
    let path = gguf_path(41);
    let devices = open_devices(Placement::One);
    let gguf = Gguf::open(&path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(Placement::One, n_layer, 16, MAX_ROWS, 64);
    opts.part.own_rows = 16;
    opts.pass_rows = 512;
    let inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    let Err(refused) = inner.with_dflash(small_dflash()) else {
        panic!("a model placed for passes took the DFlash drafter");
    };
    let said = refused.to_string();
    assert!(said.contains("layer by layer") && said.contains("512"), "{said}");
}

/// A mixture split by layers counts the DFlash drafter's taps when it is placed, so a model
/// whose options did not name the drafter's target layers refuses it by name; naming them lets
/// it take the drafter.
#[test]
fn a_dflash_drafter_is_refused_by_a_layer_split_that_did_not_name_its_layers() {
    if !enabled() || !placements().contains(&Placement::Layers) {
        return;
    }
    let path = gguf_path(41);
    let devices = open_devices(Placement::Layers);
    let gguf = Gguf::open(&path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(Placement::Layers, n_layer, 16, MAX_ROWS, MAX_ROWS);
    let inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    let file = small_dflash();
    let Err(refused) = inner.with_dflash(file.clone()) else {
        panic!("a layer split without the drafter's tap layers took the DFlash drafter");
    };
    let said = refused.to_string();
    assert!(said.contains("split by layers") && said.contains("target layers"), "{said}");
    let gguf = Gguf::open(&path).unwrap();
    let mut opts = options(Placement::Layers, n_layer, 16, MAX_ROWS, MAX_ROWS);
    opts.part.dflash_layers =
        file.config.target_layers.iter().map(|layer| *layer as usize).collect();
    let inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    inner.with_dflash(file).expect("the drafter fits the layers it names");
}

/// A pause of a pass split by layers while the device before waits in `await_room` leaves
/// no parcel of the pass in the link: the last part takes the parcels already sent into its
/// chunks before it pauses, the short request that cuts in reads its own rows, and the pass
/// goes on from where it stopped. Both answers are as they are alone. (Before the parcels
/// were drained, the short request's first step on the last part read the pass's parcel as
/// its residual and answered with wrong tokens.)
#[test]
fn a_pause_with_parcels_in_the_link_keeps_them_for_the_pass() {
    if !enabled() || !placements().contains(&Placement::Layers) {
        return;
    }
    let long = prompt(480, 7);
    let short = prompt(12, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let short_reference = reference_answer_at(&path, &short, 8);
    let long_reference = reference_answer_at(&path, &long, 8);
    let (runtime, _) = start_passing(&path, Placement::Layers, 16, 512, 16);
    let long_alone = ask(&runtime, 1, &long, 8);
    let short_alone = ask(&runtime, 2, &short, 8);
    runtime.shutdown();
    let (runtime, model) = start_serving_with_lag(
        &path,
        Placement::Layers,
        16,
        512,
        16,
        Serve::Measured,
        None,
        RuntimeConfig { warm_up: false, ..RuntimeConfig::default() },
        Some(WorkerLag::LayersAwaitAsk),
    );
    let long_rx = submit(&runtime, 3, &long, 8);
    // The long prompt's pass has begun and the last part is held after its first
    // micro-batch; the short request then asks the pass to pause while the device before
    // fills the link with the next group's parcels.
    let waited = std::time::Instant::now();
    while model.layers_lag_at() != Some(true) {
        assert!(waited.elapsed() < Duration::from_secs(60), "the last part never reached its hold");
        std::thread::sleep(Duration::from_micros(50));
    }
    let short_rx = submit(&runtime, 4, &short, 8);
    let short_got = short_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
    let long_got = long_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
    let paused = runtime.snapshot().expect("the runtime is running").counters.steps_paused;
    runtime.shutdown();
    eprintln!(
        "PAUSE LINK Layers: {paused} steps paused; short {short_got:?} (alone {short_alone:?}, \
         reference {short_reference:?}); long {long_got:?} (alone {long_alone:?}, reference \
         {long_reference:?})"
    );
    assert!(paused >= 1, "the long prompt's pass never paused");
    assert_near_the_reference("Layers, short", &path, &short, &short_got);
    assert_near_the_reference("Layers, long", &path, &long, &long_got);
}

/// A request that cuts in between the pieces of a long prompt whose K and V lie in host
/// memory: its prompt step of the own rows is a pass of one micro-batch with a copy of the far
/// slots on a loan ([`a_short_turn_after_a_history_beyond_vram_reads_it_from_a_copy`]), and it
/// must leave the paused pass its loan. Until 2026-12-09 it took it: the paused pass found no
/// loan when it went on, began again from its first layer with the n-gram feed already past
/// its rows, and the engine failed with "the rows of slot 1 start at cell 8851 and its
/// sequence is at cell 10572" (production's 35B, three times in one evening). Both answer as
/// they do alone. The long prompt goes on from a checkpoint of the history before it, so that
/// its pass starts deep in its sequence, as production's did.
#[test]
fn a_request_that_cuts_in_between_the_pieces_of_a_long_prompt_leaves_its_loan() {
    if !enabled() {
        return;
    }
    let history = prompt(200, 6);
    let long: Vec<u32> = history.iter().copied().chain(prompt(280, 7)).collect();
    // At least two decode batches of rows, so that the step is one a copy of the far slots
    // is worth, and no more than the parts' own rows.
    let short = prompt(40, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let short_reference = reference_answer_at(&path, &short, 8);
    let long_reference = reference_answer_at(&path, &long, 8);
    // Checkpoints of the history in the cache's RAM, so that the long prompt restores one.
    let config = RuntimeConfig {
        cache_ram: 256 << 20,
        checkpoint_prompt_interval: 128,
        ..RuntimeConfig::default()
    };
    for placement in placements() {
        let (runtime, _) =
            start_passing_near_with(&path, placement, 512, 64, Some(1), config.clone(), None);
        let _ = ask(&runtime, 1, &history, 4);
        let long_alone = ask(&runtime, 2, &long, 8);
        let short_alone = ask(&runtime, 3, &short, 8);
        runtime.shutdown();
        let (runtime, model) = start_passing_near_with(
            &path,
            placement,
            512,
            64,
            Some(1),
            config.clone(),
            // The pass stands still after its first micro-batch until the short request
            // comes, so a loaded thread cannot let the long pass end before it asks.
            Some(WorkerLag::AwaitAsk),
        );
        // The history's own pass warms the checkpoint and runs free; the long prompt's pass
        // is held after its first micro-batch until the short request is asked.
        model.set_await_ask(false);
        let _ = ask(&runtime, 1, &history, 4);
        model.set_await_ask(true);
        let passes_before = model.passes().expect("the parts are open");
        let begun = std::time::Instant::now();
        let (long_rx, long_first) = submit_timed(&runtime, 4, &long, 8);
        // The short request comes once the long prompt's pass has begun. The long prompt
        // restores the history's checkpoint first, and a short request asked before its pass
        // begins reads its own prompt as a pass of one micro-batch with a copy of the far
        // slots (#195), the first of two, between no pieces.
        let waited = std::time::Instant::now();
        while model.passes().expect("the parts are open") == passes_before {
            assert!(
                waited.elapsed() < Duration::from_secs(60),
                "{placement:?}: the long prompt's pass never began"
            );
            std::thread::sleep(Duration::from_micros(50));
        }
        let asked = begun.elapsed();
        let (short_rx, short_first, passes_at_short) =
            submit_timed_watching(&runtime, Some(&model), 5, &short, 8);
        let short_got = short_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
        let long_got = long_rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let paused = counters.steps_paused;
        let passes = model.passes().expect("the parts are open") - passes_before;
        let passes_at_short =
            passes_at_short.lock().unwrap().expect("the short request wrote text") - passes_before;
        runtime.shutdown();
        let (short_at, long_at) =
            (short_first.lock().unwrap().unwrap(), long_first.lock().unwrap().unwrap());
        eprintln!(
            "CUT FAR {placement:?}: short asked after {asked:?}, its first token after {:?}; the \
             long prompt's after {:?}; {paused} steps paused; {passes} passes lent for, \
             {passes_at_short} at the short request",
            short_at.duration_since(begun),
            long_at.duration_since(begun),
        );
        eprintln!(
            "CUT FAR {placement:?}: short {short_got:?} (alone {short_alone:?}, reference \
             {short_reference:?}); long {long_got:?} (alone {long_alone:?}, reference \
             {long_reference:?})"
        );
        assert!(counters.checkpoints_restored >= 1, "{placement:?}: the long prompt began at 0");
        assert!(paused >= 1, "{placement:?}: the long prompt's pass never paused");
        assert!(short_at < long_at, "{placement:?}: the short request waited for the long one");
        // The long prompt's pass alone: the short request's step runs on the own scratch.
        // By its first text its step has run and the pass is still paused; the long
        // prompt's later rows may then read as a pass of their own to copy the far slots.
        assert_eq!(
            passes_at_short, 1,
            "{placement:?}: a step between the pieces took a loan of its own"
        );
        assert_near_the_reference(&format!("{placement:?}, short"), &path, &short, &short_got);
        assert_near_the_reference(&format!("{placement:?}, long"), &path, &long, &long_got);
    }
}

/// Two long prompts that come at once, and a third that comes while one of them is read
/// layer by layer (2026-11-25: the conductor planned two prompts into one step wider than the
/// own rows while nothing generated, which the pass refuses, and the engine failed): they are
/// read one after the other, and each answers as it does alone.
#[test]
fn long_prompts_that_come_at_once_are_read_one_after_the_other() {
    if !enabled() {
        return;
    }
    let prompts = [prompt(480, 9), prompt(300, 10), prompt(400, 11)];
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let references: Vec<Vec<u32>> =
        prompts.iter().map(|p| reference_answer_at(&path, p, 8)).collect();
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let alone: Vec<Vec<u32>> =
            (prompts.iter().enumerate()).map(|(i, p)| ask(&runtime, 1 + i as u64, p, 8)).collect();
        runtime.shutdown();
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let (first, _) = submit_timed(&runtime, 10, &prompts[0], 8);
        let (second, _) = submit_timed(&runtime, 11, &prompts[1], 8);
        std::thread::sleep(Duration::from_millis(5));
        let (third, _) = submit_timed(&runtime, 12, &prompts[2], 8);
        let got: Vec<Vec<u32>> = [first, second, third]
            .into_iter()
            .map(|rx| rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap())
            .collect();
        let paused = runtime.snapshot().expect("the runtime is running").counters.steps_paused;
        runtime.shutdown();
        eprintln!("TOGETHER {placement:?}: {got:?} (alone {alone:?}), {paused} steps paused");
        // Each answers as the reference does up to near ties (`assert_near_the_reference`).
        for i in 0..prompts.len() {
            eprintln!(
                "TOGETHER {placement:?}: prompt {i}: {} tokens as the reference's, {} as alone",
                leading(&got[i], &references[i]),
                leading(&got[i], &alone[i]),
            );
            let what = format!("{placement:?}, prompt {i}");
            assert_near_the_reference(&what, &path, &prompts[i], &got[i]);
        }
    }
}

/// When a request's first text arrived, once it has.
type FirstText = Arc<Mutex<Option<std::time::Instant>>>;

/// The model's pass count when the request's first text arrived, once it has.
type PassesAtFirstText = Arc<Mutex<Option<u64>>>;

/// [`submit`], which also notes when the request's first text arrived.
fn submit_timed(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
) -> (mpsc::Receiver<Result<Vec<u32>, String>>, FirstText) {
    let (rx, first, _) = submit_timed_watching(runtime, None, id, prompt, max_tokens);
    (rx, first)
}

/// [`submit_timed`], which also notes `model`'s pass count when the request's first text
/// arrived: the sink runs on the conductor's thread before the next step is planned.
fn submit_timed_watching(
    runtime: &Runtime,
    model: Option<&Arc<Mixture>>,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
) -> (mpsc::Receiver<Result<Vec<u32>, String>>, FirstText, PassesAtFirstText) {
    let (tx, rx) = mpsc::channel();
    let first = Arc::new(Mutex::new(None));
    let passes = Arc::new(Mutex::new(None));
    let text = Arc::new(Mutex::new(String::new()));
    let sink = {
        let (text, first, passes) = (text.clone(), first.clone(), passes.clone());
        let model = model.cloned();
        EventSink::new(move |event| {
            match event {
                Event::Text(piece) => {
                    first.lock().unwrap().get_or_insert_with(std::time::Instant::now);
                    if let Some(model) = &model {
                        passes
                            .lock()
                            .unwrap()
                            .get_or_insert_with(|| model.passes().expect("the parts are open"));
                    }
                    text.lock().unwrap().push_str(&piece);
                }
                Event::Done { .. } => {
                    let _ = tx.send(Ok(tokens_of(&text.lock().unwrap())));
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
                draft: true,
                cache: true,
                structure: None,
                id: RequestId(id),
                priority: 0,
            },
            sink,
        )
        .unwrap();
    (rx, first, passes)
}

/// A test that fails while its engine is in the middle of a prompt read layer by layer leaves
/// the devices to the tests after it: its thread unwinds, the engine goes with it and stops
/// its work on the devices, and the next engine on the same devices answers in its usual
/// time, in every placement. The failure comes where the pass is surely in its middle: a
/// short request has cut in, so the pass has paused between two micro-batches with its rows
/// on loan (`a_request_cuts_in_between_the_pieces_of_a_long_prompt`), and the short answer
/// is being written.
#[test]
fn a_test_that_fails_in_the_middle_of_a_pass_leaves_the_devices_to_the_next() {
    if !enabled() {
        return;
    }
    let long = prompt(480, 7);
    let short = prompt(12, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for placement in placements() {
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let begun = std::time::Instant::now();
        let alone = ask(&runtime, 1, &short, 8);
        let usual = begun.elapsed();
        runtime.shutdown();
        let failed = std::thread::spawn({
            let (path, long, short) = (path.clone(), long.clone(), short.clone());
            move || {
                // The pass stands still after its first micro-batch until the short request
                // comes, so a loaded thread cannot let the pass end before it asks.
                let (runtime, model) = start_serving_with_lag(
                    &path,
                    placement,
                    16,
                    512,
                    16,
                    Serve::Measured,
                    None,
                    RuntimeConfig::default(),
                    Some(WorkerLag::AwaitAsk),
                );
                let passes = model.passes().expect("the parts are open");
                let (long_rx, _) = submit_timed(&runtime, 2, &long, 8);
                // The short request comes once the long prompt's pass has begun.
                let waited = std::time::Instant::now();
                while model.passes().expect("the parts are open") == passes {
                    assert!(
                        waited.elapsed() < Duration::from_secs(60),
                        "the long prompt's pass never began"
                    );
                    std::thread::sleep(Duration::from_micros(50));
                }
                let (_short_rx, short_first) = submit_timed(&runtime, 3, &short, 8);
                let deadline = std::time::Instant::now() + Duration::from_secs(60);
                while short_first.lock().unwrap().is_none() {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the short request wrote nothing"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }
                // The long prompt's pass has paused and has not ended.
                let paused = runtime.snapshot().map_or(0, |s| s.counters.steps_paused) >= 1
                    && long_rx.try_recv().is_err();
                panic!("a failure on purpose, with the long prompt's pass paused: {paused}");
            }
        })
        .join();
        let message = failed.expect_err("the test on the thread failed");
        let message = message.downcast_ref::<String>().cloned().unwrap_or_default();
        // The next engine on the same devices.
        let begun = std::time::Instant::now();
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let started = begun.elapsed();
        let begun = std::time::Instant::now();
        let after = submit(&runtime, 4, &short, 8).recv_timeout(Duration::from_secs(60));
        let took = begun.elapsed();
        runtime.shutdown();
        eprintln!(
            "AFTER {placement:?}: {message}; the next engine started in {started:?} and answered \
             in {took:?} (alone before: {usual:?})"
        );
        let after = after.expect("the next engine answers within a minute").unwrap();
        assert!(message.ends_with("paused: true"), "{placement:?}: the failure came too late");
        assert_eq!(after.len(), alone.len(), "{placement:?}: {after:?} after the failed test");
        assert_near_the_reference(&format!("{placement:?}, after"), &path, &short, &after);
    }
}

/// An engine whose device fails in the step of a prompt read layer by layer ends the request
/// with an error, and the test that asked fails; the next engine on the same devices answers
/// in its usual time, in every placement. The last device fails as the step begins
/// (`ares_runtime::testing::Faulty`), so that in a split the other device has enqueued its
/// part of the pass and waits for this one's: those waits are given up, and nothing of the
/// failed engine stays on the devices. (With both devices on every layer the other device's
/// thread waited in the driver for the inbox of its next micro-batch behind kernels that
/// waited for the failed device, its device at 100 % for good, and the request, the engine's
/// end and the next test with it: the hang of #67. In the split by layers it gave up after 30
/// s.)
#[test]
fn an_engine_whose_device_fails_in_a_pass_leaves_the_devices_to_the_next() {
    use ares_runtime::testing::{Failure, Fault, Faulty};
    if !enabled() {
        return;
    }
    let long = prompt(480, 7);
    let short = prompt(12, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for placement in placements() {
        let devices = open_devices(placement);
        // The steps are numbered from the first request's: no warm-up.
        let fault = Fault { device: devices.len() - 1, step: 1, how: Failure::Error };
        let gguf = Gguf::open(&path).unwrap();
        let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
        let mut opts = options(placement, n_layer, 16, MAX_ROWS, 16);
        opts.pass_rows = 512;
        let inner = Arc::new(
            Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap(),
        );
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            warm_up: false,
            ..RuntimeConfig::default()
        };
        let model: Arc<dyn Model> = Arc::new(Faulty::new(made(&inner, Cache::On), fault));
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        let begun = std::time::Instant::now();
        let failed = submit(&runtime, 1, &long, 8).recv_timeout(Duration::from_secs(60));
        let ended = begun.elapsed();
        let failure = runtime.failure();
        drop(runtime);
        drop(inner);
        let failed = failed.expect("the request ends within a minute");
        assert!(failed.is_err(), "{placement:?}: the pass did not fail: {failed:?}");
        // The next engine on the same devices.
        let begun = std::time::Instant::now();
        let (runtime, _) = start_passing(&path, placement, 16, 512, 16);
        let started = begun.elapsed();
        let begun = std::time::Instant::now();
        let after = submit(&runtime, 2, &short, 8).recv_timeout(Duration::from_secs(60));
        let took = begun.elapsed();
        runtime.shutdown();
        eprintln!(
            "AFTER-ERROR {placement:?}: {failed:?} after {ended:?} (the engine: {failure:?}); \
             the next engine started in {started:?} and answered in {took:?}"
        );
        // The other device gives up at once, not when its step has stood still for 30 s.
        assert!(ended < Duration::from_secs(20), "{placement:?}: the failure took {ended:?}");
        let after = after.expect("the next engine answers within a minute").unwrap();
        assert_near_the_reference(&format!("{placement:?}, after an error"), &path, &short, &after);
    }
}

/// The engine over the made-up model at `path` with both devices on every layer, whose prompts
/// of more than `own` rows run layer by layer, with the part `wrapped` makes of the model in
/// front and a step that may stand still for `stall`. No warm-up: its steps are the requests'.
fn start_shared(
    path: &std::path::Path,
    own: u32,
    stall: Duration,
    lag: Option<WorkerLag>,
    wrapped: impl FnOnce(Wrapped) -> Arc<dyn Model>,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(Placement::Shared);
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(Placement::Shared, n_layer, 16, MAX_ROWS, own);
    opts.pass_rows = 512;
    opts.stall = stall;
    opts.worker_lag = lag;
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let model = wrapped(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// What an engine that has gone left behind: the threads of its devices, and the bytes this
/// process holds of every device (as NVML says it, when it does).
fn left_behind() -> (usize, Vec<u64>) {
    let threads = std::fs::read_dir("/proc/self/task")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|task| std::fs::read_to_string(task.path().join("comm")).ok())
        .filter(|name| name.starts_with("ares-device"))
        .count();
    let held = ares_cuda::devices()
        .expect("the CUDA driver")
        .iter()
        .map(|device| ares_cuda::device_use(device.pci).map_or(0, |used| used.own))
        .collect();
    (threads, held)
}

/// With both devices on every layer, a pass whose worker's thread comes to the picks of each
/// layer after the mixer's thread has enqueued the next layer's answers, and starts as the
/// reference does (later tokens of a made-up model follow near ties, which the order of the
/// experts' sums flips, also between two runs of the same engine: see
/// [`a_prompt_read_layer_by_layer_gives_the_reference_answer`]). Only a pass of up to four
/// micro-batches lets the mixer's thread get there (its ring of inboxes), so short prompts alone
/// stood still on main of 2026-12-01 (#135): the worker waited for a count of layers the mixer
/// had left behind, the mixer for the worker's output.
#[test]
fn a_pass_whose_worker_comes_late_to_every_layer_answers() {
    if !enabled() || !placements().contains(&Placement::Shared) {
        return;
    }
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for rows in [20, 40, 64] {
        let prompt = prompt(rows, 5);
        let lag = Some(WorkerLag::Overtaken);
        let (runtime, _) =
            start_shared(&path, 16, Duration::from_secs(10), lag, |model| Arc::new(model));
        let answer = submit(&runtime, 1, &prompt, 8).recv_timeout(Duration::from_secs(60));
        let failure = runtime.failure();
        runtime.shutdown();
        let answer = answer.expect("the request ends within a minute");
        let answer =
            answer.unwrap_or_else(|e| panic!("{rows} rows: {e} (the engine: {failure:?})"));
        assert_eq!(answer.len(), 8);
        assert_near_the_reference(&format!("{rows} rows"), &path, &prompt, &answer[..2]);
    }
}

/// With both devices on every layer, a worker whose thread stands still after it has seen that the
/// mixer has not let a piece of a pass run, until the mixer has let it run and paused the pass before
/// the next, runs the piece as well. It took the pause for that piece and left it out, and both
/// devices waited for each other until the engine gave the step up: with a request that cut into a
/// long prompt on a busy machine.
#[test]
fn a_pause_that_overtakes_the_workers_look_leaves_no_piece_of_a_pass_out() {
    if !enabled() || !placements().contains(&Placement::Shared) {
        return;
    }
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let (long, short) = (prompt(480, 7), prompt(12, 8));
    let lag = Some(WorkerLag::BetweenLooks);
    let (runtime, model) =
        start_shared(&path, 16, Duration::from_secs(5), lag, |model| Arc::new(model));
    let long_rx = submit(&runtime, 1, &long, 8);
    let begun = std::time::Instant::now();
    while model.between_looks() != Some(true) {
        assert!(begun.elapsed() < Duration::from_secs(60), "the worker never reached its hold");
        std::thread::sleep(Duration::from_micros(50));
    }
    let short_rx = submit(&runtime, 2, &short, 8);
    let short_got = short_rx.recv_timeout(Duration::from_secs(60));
    let long_got = long_rx.recv_timeout(Duration::from_secs(60));
    let paused = runtime.snapshot().map_or(0, |s| s.counters.steps_paused);
    let failure = runtime.failure();
    drop(model);
    runtime.shutdown();
    let answer = |got: Result<Result<Vec<u32>, String>, _>| {
        got.expect("the request ends within a minute")
            .unwrap_or_else(|e| panic!("{e} (the engine: {failure:?})"))
    };
    let (short_got, long_got) = (answer(short_got), answer(long_got));
    assert!(paused >= 1, "the long prompt's pass never paused");
    assert_near_the_reference("short", &path, &short, &short_got);
    assert_near_the_reference("long", &path, &long, &long_got[..1]);
}

/// With both devices on every layer, a pass whose worker's thread stands still in the first layer
/// between its wait for a micro-batch's input and the kernel that reads it gives the bits of one that
/// is not held back. The worker has one buffer for the rows the mixer sends; in the first layer
/// nothing kept the mixer from writing the next micro-batch's there before the worker had read, and
/// the answer came from a mix of two micro-batches' rows. In both roles of the worker: with shared
/// recurrent heads the mixer gets one micro-batch ahead there at most, with experts only nothing holds
/// it at all. Every miss is uploaded, as the CPU's share, which goes by its times, moves the bits.
#[test]
fn a_worker_late_to_read_its_input_in_the_first_layer_of_a_pass_changes_no_bit() {
    if !enabled() || !placements().contains(&Placement::Shared) {
        return;
    }
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let prompt = prompt(400, 5);
    let mut wrong = Vec::new();
    for role in ["shared heads", "experts only"] {
        let _role = with_worker_of_experts(role == "experts only");
        let [free, late] = [None, Some(WorkerLag::Input(Duration::from_millis(2)))].map(|lag| {
            let (runtime, _) = start_serving_with_lag(
                &path,
                Placement::Shared,
                16,
                512,
                32,
                Serve::Stream,
                None,
                RuntimeConfig::default(),
                lag,
            );
            let (tokens, probs) = ask_sampled(&runtime, 1, &prompt, 1, probed(), true);
            runtime.shutdown();
            let best: Vec<(u32, u32)> =
                probs[0].alternatives.iter().map(|a| (a.token, a.logprob.to_bits())).collect();
            (tokens, best)
        });
        assert_near_the_reference_after_drift(role, &path, &prompt, &free.0);
        if free != late {
            wrong.push(role);
        }
    }
    assert!(wrong.is_empty(), "the late worker read another micro-batch's rows: {wrong:?}");
}

/// How an engine on two devices comes to its end in
/// [`an_engine_that_failed_gives_its_threads_and_its_memory_back`].
#[derive(Clone, Copy, Debug)]
enum End {
    /// A pass stands still: the worker's thread stops at this layer of it.
    Still(usize),
    /// Device part and step (the first is a pass) at whose beginning the part fails.
    Fails(usize, u64),
    /// The same with a panic.
    Panics(usize, u64),
}

/// With both devices on every layer, an engine that fails ends its threads and gives the memory
/// of both devices back, and the next engine on them answers, whatever the kernels of the failed
/// one were waiting for: each device's wait for the other's, so a thread that stops, in a pass or
/// between tokens, leaves the other device's kernels behind that nobody will serve (#135: the
/// mixer's kernels spun for four billion polls, its thread waited for them in the driver, the
/// memory of both devices stayed taken and no model could be loaded).
#[test]
fn an_engine_that_failed_gives_its_threads_and_its_memory_back() {
    use ares_runtime::testing::{Failure, Fault, Faulty};
    if !enabled() || !placements().contains(&Placement::Shared) {
        return;
    }
    let long = prompt(60, 7);
    let short = prompt(12, 8);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let stall = Duration::from_secs(3);
    // What an engine that answers holds of each device.
    let healthy = |what: &str| {
        let (runtime, _) = start_shared(&path, 16, stall, None, |model| Arc::new(model));
        let answer = ask(&runtime, 1, &short, 8);
        let (_, up) = left_behind();
        runtime.shutdown();
        drop(runtime);
        assert_near_the_reference(what, &path, &short, &answer);
        up
    };
    let up = healthy("before");
    let (_, before) = left_behind();
    // The measure sees an engine's memory, so that it means something once one has gone.
    assert!(
        up.iter().zip(&before).all(|(up, before)| up > before),
        "NVML sees no memory of an engine: {up:?} bytes while it ran, {before:?} after"
    );
    let ends = [End::Still(0), End::Still(2)]
        .into_iter()
        .chain([0, 1].into_iter().flat_map(|d| [1, 3, 5].map(|step| End::Fails(d, step))))
        .chain([0, 1].into_iter().flat_map(|d| [1, 4].map(|step| End::Panics(d, step))));
    for end in ends {
        let (lag, fault) = match end {
            End::Still(layer) => (Some(WorkerLag::Stuck(layer)), None),
            End::Fails(device, step) => (None, Some(Fault { device, step, how: Failure::Error })),
            End::Panics(device, step) => (None, Some(Fault { device, step, how: Failure::Panic })),
        };
        let (runtime, _) = start_shared(&path, 16, stall, lag, |model| match fault {
            Some(fault) => Arc::new(Faulty::new(model, fault)),
            None => Arc::new(model),
        });
        let begun = std::time::Instant::now();
        let failed = submit(&runtime, 1, &long, 16).recv_timeout(Duration::from_secs(60));
        let ended = begun.elapsed();
        let begun = std::time::Instant::now();
        drop(runtime);
        let stopped = begun.elapsed();
        let (threads, after) = left_behind();
        eprintln!(
            "END {end:?}: {failed:?} after {ended:?}, stopped in {stopped:?}; {threads} device \
             threads left; held of the devices {before:?} bytes before, {after:?} after"
        );
        let failed = failed.expect("the request ends within a minute");
        assert!(failed.is_err(), "{end:?}: the step did not fail: {failed:?}");
        assert!(stopped < Duration::from_secs(5), "{end:?}: the engine stopped in {stopped:?}");
        assert_eq!(threads, 0, "{end:?}: threads left behind");
        for (device, (before, after)) in before.iter().zip(&after).enumerate() {
            assert!(
                *after <= before + (32 << 20),
                "{end:?}: device {device} holds {after} bytes, {before} before"
            );
        }
        healthy(&format!("after {end:?}"));
    }
}

/// A prompt read layer by layer with few enough rows has the CPU compute the experts it misses
/// that are in RAM (`Serve::Cpu`: every one it can): the micro-batches' mixed input reaches the
/// host in the layout of all the pass's rows, and the CPU's sums go into their chunks' rows.
/// The prompt's token is the reference's in every placement.
#[test]
fn a_prompt_read_layer_by_layer_has_the_cpu_compute_its_misses() {
    if !enabled() {
        return;
    }
    let warm_up = prompt(400, 9);
    let prompt = prompt(400, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&path, &prompt, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    for placement in placements() {
        // The same in steps of the own rows, whose misses the CPU takes as well.
        let (runtime, _) = start_serving(&path, placement, 16, 0, 32, Serve::Cpu, Some(16 << 20));
        let _ = ask(&runtime, 1, &warm_up, 4);
        let steps = ask(&runtime, 2, &prompt, 16);
        runtime.shutdown();
        let (runtime, model) =
            start_serving(&path, placement, 16, 512, 32, Serve::Cpu, Some(16 << 20));
        // A first prompt brings experts into RAM, whose misses the CPU takes.
        let _ = ask(&runtime, 1, &warm_up, 4);
        let passed = ask(&runtime, 2, &prompt, 16);
        let wide = model.wide_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "PASS-CPU {placement:?}: {} tokens as the reference's (in steps: {}), {} as the \
             steps'; {} experts missed, {} on the CPU for {} pairs; {passed:?} {steps:?} \
             {reference:?}",
            leading(&passed, &reference),
            leading(&steps, &reference),
            leading(&passed, &steps),
            wide.missing,
            wide.cpu_experts,
            wide.cpu_pairs,
        );
        assert!(wide.cpu_experts > 0, "{placement:?}: the CPU computed nothing");
        // Which misses the CPU takes depends on the times it measures, and its 8-bit rows
        // flip a made-up model's near ties after the prompt from run to run (in steps too):
        // the prompt's own token is the reference's.
        assert_near_the_reference(&format!("{placement:?}"), &path, &prompt, &passed[..1]);
    }
}

/// The CPU computes the misses of a prompt read layer by layer from the prompt's own rows when other
/// requests cut in between its micro-batches: one of few rows, whose steps write the scratch that the
/// copy of the micro-batch before reads, which waits for the link here; and one of more rows, whose
/// step leaves its own rows for the CPU. The part compares what it gives the CPU with what the device
/// had, byte for byte ([`WorkerLag::Copies`]), and the engine fails where they differ. (Without the
/// wait, or the second place for the rows, the log-probabilities behind the prompt were 0.17 to 0.5
/// apart, and nothing said so.)
#[test]
fn the_cpu_reads_the_rows_of_a_paused_pass_whatever_runs_between_its_pieces() {
    if !enabled() {
        return;
    }
    let (warm_up, long) = (prompt(400, 9), prompt(400, 5));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for rows in [6, 30] {
        let (runtime, model) = start_serving_with_lag(
            &path,
            Placement::One,
            16,
            512,
            32,
            Serve::Cpu,
            Some(16 << 20),
            RuntimeConfig::default(),
            Some(WorkerLag::Copies),
        );
        model.set_await_ask(false);
        let _ = ask(&runtime, 1, &warm_up, 4);
        model.set_await_ask(true);
        let (passes, on_cpu) = (model.passes().unwrap(), model.wide_stats().unwrap().cpu_experts);
        let long_rx = submit(&runtime, 2, &long, 1);
        let waited = std::time::Instant::now();
        while model.passes().unwrap() == passes {
            assert!(waited.elapsed() < Duration::from_secs(60), "the pass never began");
            std::thread::sleep(Duration::from_micros(50));
        }
        let short_rx = submit(&runtime, 3, &prompt(rows, 8), 4);
        for (what, rx) in [("the short request", short_rx), ("the long prompt", long_rx)] {
            let answer = rx.recv_timeout(Duration::from_secs(300)).unwrap();
            assert!(answer.is_ok(), "beside {rows} rows, {what}: {answer:?}");
        }
        let paused = runtime.snapshot().expect("the runtime is running").counters.steps_paused;
        let on_cpu = model.wide_stats().unwrap().cpu_experts - on_cpu;
        runtime.shutdown();
        eprintln!("PAUSED ROWS {rows}: {paused} steps paused, {on_cpu} experts on the CPU");
        assert!(paused > 0 && on_cpu > 0, "{paused} steps paused, {on_cpu} experts on the CPU");
    }
}

/// [`start_at`] whose prompts read alone run layer by layer in steps of up to `pass_rows`
/// rows (0: in steps of the own scratch), in micro-batches of `own` rows.
fn start_passing(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
) -> (Runtime, Arc<Mixture>) {
    start_serving(path, placement, pages, pass_rows, own, Serve::Measured, None)
}

/// A prompt read layer by layer saves the state where checkpoints of the prefix cache are due
/// inside it, layer by layer as it goes past them, and is not cut there: a later prompt that
/// shares the first part resumes from such a checkpoint and answers as the reference does, in
/// every placement.
fn a_prompt_read_layer_by_layer_leaves_checkpoints_inside_it_as_set() {
    if !enabled() {
        return;
    }
    let first = prompt(400, 5);
    let mut later = first[..300].to_vec();
    later.extend(prompt(60, 11));
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let reference = reference_answer_at(&path, &later, 16);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let config = RuntimeConfig {
        cache_ram: 256 << 20,
        checkpoint_prompt_interval: 128,
        ..RuntimeConfig::default()
    };
    for placement in placements() {
        let (runtime, _) = start_serving_with(
            &path,
            placement,
            16,
            512,
            32,
            Serve::Measured,
            None,
            config.clone(),
        );
        let _ = ask(&runtime, 1, &first, 4);
        let saved = runtime.snapshot().expect("the runtime runs").counters;
        let again = ask(&runtime, 2, &later, 16);
        let counters = runtime.snapshot().expect("the runtime runs").counters;
        runtime.shutdown();
        eprintln!(
            "INSIDE {placement:?}: {} checkpoints after the first prompt ({} prompt rows), the \
             later one {} restored, {} rows computed in all; {} tokens as the reference's",
            saved.checkpoints_saved,
            saved.prefill_rows,
            counters.checkpoints_restored,
            counters.prefill_rows,
            leading(&again, &reference),
        );
        assert!(saved.checkpoints_saved >= 2, "{placement:?}: no checkpoint inside the pass");
        assert!(counters.checkpoints_restored >= 1, "{placement:?}: nothing was restored");
        assert_near_the_reference_after_drift(&format!("{placement:?}"), &path, &later, &again);
    }
}

/// The test above with the passes handed over in groups, and with each device reading all the
/// rows in turn (what the first pass after a load, and every pass where groups lose, does).
#[test]
fn a_prompt_read_layer_by_layer_leaves_checkpoints_inside_it() {
    for handing in [HandOver::Groups, HandOver::Whole] {
        let _mode = handing_as(handing);
        eprintln!("HAND-OVER {handing:?}");
        a_prompt_read_layer_by_layer_leaves_checkpoints_inside_it_as_set();
    }
}

/// An agent's next turn right after a short one, with one checkpoint place: the short turn's
/// end state is saved with the next record, the next turn restores it in that record, and its
/// rows are read layer by layer with checkpoints due inside them, whose places are taken
/// before the record is written and give the end state up. The save still runs before the
/// restore, and the turn answers as the reference does, in every placement. (Without it the
/// restore read a place nothing was saved in, and the step failed: "the rows of slot 0 start
/// at cell 53 and its sequence is at cell 0".)
#[test]
fn a_turn_read_layer_by_layer_from_an_end_state_saved_with_its_record_answers_as_the_reference() {
    if !enabled() {
        return;
    }
    let first = prompt(50, 5);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    for placement in placements() {
        // The bytes of one checkpoint, for a budget that holds one.
        let (probe, inner) = start_passing(&path, placement, 16, 512, 32);
        let bytes = inner.prefix_cache().expect("the model takes part in the cache").bytes();
        probe.shutdown();
        let config = RuntimeConfig {
            cache_ram: bytes + bytes / 2,
            checkpoint_prompt_interval: 128,
            ..RuntimeConfig::default()
        };
        let (runtime, _) =
            start_serving_with(&path, placement, 16, 512, 32, Serve::Measured, None, config);
        // Less than a page with its answer: the end state is the one checkpoint.
        let start = runtime.snapshot().expect("the runtime runs").counters;
        let said = ask(&runtime, 1, &first, 4);
        let saved = runtime.snapshot().expect("the runtime runs").counters;
        let mut next = first.clone();
        next.extend(&said);
        next.extend(prompt(300, 11));
        let again = ask(&runtime, 2, &next, 16);
        let counters = runtime.snapshot().expect("the runtime runs").counters;
        runtime.shutdown();
        let saves = saved.checkpoints_saved - start.checkpoints_saved;
        assert_eq!(saves, 1, "{placement:?}: the end state is saved");
        let restores = counters.checkpoints_restored - saved.checkpoints_restored;
        assert_eq!(restores, 1, "{placement:?}: the end state is restored");
        let replayed = counters.replay_rows - saved.replay_rows;
        assert_eq!(replayed, 0, "{placement:?}: nothing is replayed");
        assert_near_the_reference_after_drift(&format!("{placement:?}"), &path, &next, &again);
    }
}

/// [`start_passing`] with the parts opened for steps of up to `wide` rows, of which those
/// wider than `own` run on VRAM the expert slots lend: a pass may run its micro-batches
/// there (#409).
fn start_passing_wide(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    wide: u32,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    let serve = Serve::Measured;
    start_passing_wide_on(devices, path, placement, pages, pass_rows, own, wide, false, serve, 0)
}

/// [`start_passing_wide`] on `devices` of any backend, the ones `placement` names, with the
/// model's MTP block when `mtp` and the misses served as `serve` says (every one uploaded where
/// the CPU's rows are to move no near tie a pass's residual left), with `cache_ram` bytes of RAM
/// for the prompt cache.
#[allow(clippy::too_many_arguments)]
fn start_passing_wide_on<D: GpuDevice>(
    devices: Vec<D>,
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    wide: u32,
    mtp: bool,
    serve: Serve,
    cache_ram: u64,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let cells = if mtp { 600 } else { CELLS };
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, wide);
    opts.part.cells = cells;
    opts.part.own_rows = own;
    opts.pass_rows = pass_rows;
    opts.serve = serve;
    let inner = open_mixture(gguf, mtp.then(|| draft_path(1)).as_deref(), &devices, opts, cells);
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        cache_ram,
        ..Default::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    (runtime, inner)
}

/// [`start_passing`] whose misses are served as `serve` says, with `slot_bytes` bytes of
/// expert slots in VRAM per device when given.
fn start_serving(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    serve: Serve,
    slot_bytes: Option<u64>,
) -> (Runtime, Arc<Mixture>) {
    let config = RuntimeConfig::default();
    start_serving_with(path, placement, pages, pass_rows, own, serve, slot_bytes, config)
}

/// [`start_serving`] with the runtime's settings `config` (its pages, cells per page and
/// slots are the test's).
#[allow(clippy::too_many_arguments)]
fn start_serving_with(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    serve: Serve,
    slot_bytes: Option<u64>,
    config: RuntimeConfig,
) -> (Runtime, Arc<Mixture>) {
    start_serving_with_lag(path, placement, pages, pass_rows, own, serve, slot_bytes, config, None)
}

/// [`start_serving_with`] whose test holds a part back with `lag` ([`WorkerLag`]).
#[allow(clippy::too_many_arguments)]
fn start_serving_with_lag(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    serve: Serve,
    slot_bytes: Option<u64>,
    config: RuntimeConfig,
    lag: Option<WorkerLag>,
) -> (Runtime, Arc<Mixture>) {
    let handing = HANDING.get();
    start_serving_handing(
        path, placement, pages, pass_rows, own, serve, slot_bytes, config, lag, handing,
    )
}

/// [`start_serving_with_lag`] whose passes are handed over from device to device as `handing`
/// says.
#[allow(clippy::too_many_arguments)]
fn start_serving_handing(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    serve: Serve,
    slot_bytes: Option<u64>,
    config: RuntimeConfig,
    lag: Option<WorkerLag>,
    handing: HandOver,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    start_serving_on(
        devices, path, placement, pages, pass_rows, own, serve, slot_bytes, config, lag, handing,
    )
}

/// [`start_serving_handing`] on `devices` of any backend, the ones `placement` names.
#[allow(clippy::too_many_arguments)]
fn start_serving_on<D: GpuDevice>(
    devices: Vec<D>,
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    pass_rows: u32,
    own: u32,
    serve: Serve,
    slot_bytes: Option<u64>,
    config: RuntimeConfig,
    lag: Option<WorkerLag>,
    handing: HandOver,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, own);
    opts.pass_rows = pass_rows;
    opts.serve = serve;
    opts.worker_lag = lag;
    opts.hand_over = handing;
    if slot_bytes.is_some() {
        opts.slot_bytes = slot_bytes;
        opts.reserve = None;
    }
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config = RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..config };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// The rows of a step on VRAM the made-up model's expert slots lend.
const LENT_ROWS: u32 = 32;

/// The rows of a step the model takes, and those in its parts' own memory.
fn runtime_rows<B: MixtureGpu>(model: &Mixture<B>) -> (u32, u32) {
    (model.max_rows(), model.own_rows())
}

/// [`start_at`] with steps of up to `rows` rows, of which those wider than `own` run on
/// VRAM the expert slots lend.
fn start_lending(
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    rows: u32,
    own: u32,
) -> (Runtime, Arc<Mixture>) {
    start_lending_on(open_devices(placement), path, placement, pages, rows, own)
}

/// [`start_lending`] on `devices` of any backend, the ones `placement` names.
fn start_lending_on<D: GpuDevice>(
    devices: Vec<D>,
    path: &std::path::Path,
    placement: Placement,
    pages: u32,
    rows: u32,
    own: u32,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, rows);
    opts.part.own_rows = own;
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config =
        RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..RuntimeConfig::default() };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// Models whose experts are stored in other weight types than the real file's, through the
/// runtime in every placement: a prompt read in wide steps (the many-row kernels of the
/// types, with experts fetched) and the tokens after it (the decode kernels), against the
/// CPU reference of the model. Every token of the answer is judged up to near ties
/// ([`assert_near_the_reference`]): two runs are not bit-equal (#73), and a count of tokens
/// equal to the reference's failed at a near tie of the second token (#158). Where the answers
/// part from the reference's, the routers picked at near ties along the prompt (#168,
/// `qwen4exp_device`'s `picks_that_are_not_the_references_are_near_ties`).
#[test]
fn models_of_other_expert_types_answer_as_the_reference_in_every_placement() {
    if !enabled() {
        return;
    }
    let prompt = prompt(200, 5);
    for (gate_ty, down_ty) in [
        (GgmlType::Q4_K, GgmlType::Q8_0),
        (GgmlType::BF16, GgmlType::Q4_0),
        (GgmlType::IQ3_S, GgmlType::IQ4_XS),
        (GgmlType::Q5_1, GgmlType::TQ2_0),
    ] {
        let path = gguf_path_of(1, gate_ty, down_ty);
        for placement in placements() {
            let (runtime, model) =
                start_at(&path, placement, 16, RuntimeConfig::default(), WIDE_ROWS);
            let got = ask(&runtime, 1, &prompt, 16);
            let wide = model.wide_stats().expect("the parts are open");
            runtime.shutdown();
            eprintln!(
                "TYPES {gate_ty} and {down_ty}, {placement:?}: {} layers of wide steps picked {} \
                 experts, {} without a slot",
                wide.layers, wide.picked, wide.missing
            );
            assert!(wide.layers > 0, "{placement:?}: the prompt ran in no wide step");
            let what = format!("{gate_ty} and {down_ty}, {placement:?}");
            assert_near_the_reference_after_drift(&what, &path, &prompt, &got);
        }
    }
}

/// The many-row kernels written once (`kernels/expertrows_tile.cuh`) in a whole model, on f16 rows and on
/// bytes, which a probe chooses at load and a test has to name: no other made-up model here has experts of their
/// widths with enough rows an expert. A prompt in steps of 64 rows, and one read layer by layer whose chunk takes
/// its rows from micro-batches of 64 and 16, so that each part of them is copied to its place in the chunk.
#[test]
fn prompts_on_either_form_of_the_experts_rows_answer_as_the_reference() {
    use ares_gpu::RowsForm;
    if !enabled() {
        return;
    }
    let (gate_ty, down_ty) = (GgmlType::IQ3_S, GgmlType::Q4_K);
    let mut synthetic = model(1);
    synthetic.shape.expert_ff = 256;
    // The most picks whose step of eight rows fits the 48 slots: eight rows an expert in 64.
    synthetic.shape.n_expert_used = 6;
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-1-forms.gguf");
    std::fs::write(&path, synthetic.bytes_with_experts(gate_ty, down_ty))
        .expect("the test directory is writable");
    let shape = ares_cuda::ExpertShape {
        n_embd: synthetic.shape.n_embd as u32,
        n_ff: 256,
        n_experts: synthetic.shape.n_expert as u32,
        top_k: 6,
        gate_ty,
        down_ty,
        form: ares_cuda::ExpertForm::PLAIN,
    };
    let assume = |form| {
        for device in 0..device_count().expect("the CUDA driver") {
            ares_cuda::ExpertRowKernels::assume(device, &shape, form);
        }
    };
    let (short, long) = (prompt(200, 5), prompt(400, 5));
    for (form, chosen) in [(RowsForm::Halves, 1), (RowsForm::Bytes, 2)] {
        assume(Some(form));
        for placement in placements() {
            let ran = |model: &Mixture| {
                let reports = model.reports();
                let rows: Vec<_> = reports.iter().flat_map(|part| &part.expert_rows).collect();
                assert!(!rows.is_empty(), "{placement:?}: no part has the kernels");
                for (of, tiles) in rows {
                    assert_eq!(*of, shape);
                    assert!(tiles.iter().all(|tile| tile.chosen == chosen), "{form:?}: {tiles:?}");
                }
            };
            let (runtime, model) =
                start_at(&path, placement, 16, RuntimeConfig::default(), WIDE_ROWS);
            ran(&model);
            let stepped = ask(&runtime, 1, &short, 16);
            let wide = model.wide_stats().expect("the parts are open");
            runtime.shutdown();
            assert!(wide.layers > 0, "{placement:?}: the prompt ran in no wide step");
            let what = format!("{form:?}, {placement:?}, wide steps");
            assert_near_the_reference_after_drift(&what, &path, &short, &stepped);

            let (runtime, model) = start_passing_wide(&path, placement, 16, 512, 16, 64);
            ran(&model);
            assert_eq!(model.pass_micro(), Some(64), "{placement:?}");
            let passed = ask(&runtime, 1, &long, 16);
            let stats = model.take_store_stats().expect("the parts are open");
            runtime.shutdown();
            assert!(stats.scratch_loans >= 1, "{placement:?}: no pass lent VRAM");
            let what = format!("{form:?}, {placement:?}, a pass");
            assert_near_the_reference_after_drift(&what, &path, &long, &passed);
        }
    }
    assume(None);
}

#[test]
fn the_samplers_settings_of_a_request_reach_this_model_too() {
    if !enabled() {
        return;
    }
    let prompt = prompt(21, 3);
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    for placement in placements() {
        let (runtime, model) = start(1, placement, 16, RuntimeConfig::default());
        warm(&model);
        let (plain, none) = ask_sampled(&runtime, 1, &prompt, 24, greedy.clone(), true);
        assert!(none.is_empty(), "{placement:?}: probabilities nobody asked for");
        // The model's own probabilities come with every token of the reply,
        // and the most probable alternative of a greedy reply is its token.
        // The request says no drafts, which this model does not make anyway:
        // the two work together.
        let asking = Sampling {
            logprobs: Some(LogprobRequest { top: 3, after_chain: false }),
            ..greedy.clone()
        };
        let (again, probs) = ask_sampled(&runtime, 2, &prompt, 24, asking, false);
        assert_eq!(again, plain, "{placement:?}: asking for probabilities changed the reply");
        assert_eq!(probs.len(), plain.len(), "{placement:?}");
        for (token, said) in plain.iter().zip(&probs) {
            assert_eq!(said.token, *token, "{placement:?}");
            assert_eq!(said.alternatives[0].token, *token, "{placement:?}");
            assert!(said.logprob <= 0.0 && said.alternatives.len() == 3, "{placement:?}");
        }
        // A token that must not be picked is not, and the best of the rest is.
        // The probabilities are the model's own, so the banned token is still
        // the most probable and the one picked is the next.
        let banned = Sampling {
            logit_bias: vec![LogitBias { key: BiasKey::Token(plain[0]), bias: None }],
            logprobs: Some(LogprobRequest { top: 2, after_chain: false }),
            ..greedy.clone()
        };
        let (after_ban, probs) = ask_sampled(&runtime, 3, &prompt, 24, banned, true);
        assert_ne!(after_ban[0], plain[0], "{placement:?}: the ban");
        assert_eq!(probs[0].alternatives[0].token, plain[0], "{placement:?}");
        assert_eq!(after_ban[0], probs[0].alternatives[1].token, "{placement:?}");
        assert_nothing_missed(&model, "the answers with filled tiers");
        runtime.shutdown();
    }
}

#[test]
fn a_model_with_no_drafter_of_its_own_is_not_drafted_for_even_from_a_text_that_repeats() {
    if !enabled() {
        return;
    }
    for placement in placements() {
        // The model has no draft head built yet, and the n-gram drafter
        // takes part only next to a model drafter, never alone. The
        // text repeats, so that the n-gram drafter would have drafts to offer, and
        // the runtime has the room for windows of eight rows all the same.
        let mut prompt = prompt(12, 5);
        prompt.extend_from_within(..);
        prompt.extend_from_within(..12);
        let config = RuntimeConfig { window_rows: 8, ..RuntimeConfig::default() };
        let (runtime, model) = start(2, placement, 16, config);
        warm(&model);
        let answer = ask(&runtime, 1, &prompt, 160);
        assert_nothing_missed(&model, "an answer with filled tiers");
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        runtime.shutdown();
        eprintln!(
            "RES {placement:?}: {} tokens, draft rows {}, drafts accepted {}, rejected {}",
            answer.len(),
            counters.draft_rows,
            counters.drafts_accepted,
            counters.drafts_rejected
        );
        assert!(answer.len() > 12, "{placement:?}: the answer is {} tokens", answer.len());
        assert_eq!(counters.draft_rows, 0, "{placement:?}: draft rows in a step");
        assert_eq!(counters.drafts_accepted, 0, "{placement:?}");
        assert_eq!(counters.drafts_rejected, 0, "{placement:?}");
    }
}

#[test]
fn two_sequences_at_once_say_what_each_says_alone() {
    if !enabled() {
        return;
    }
    let (a, b) = (prompt(19, 7), prompt(23, 8));
    for placement in placements() {
        let (runtime, model) = start(3, placement, 16, RuntimeConfig::default());
        warm(&model);
        let alone = (ask(&runtime, 1, &a, 30), ask(&runtime, 2, &b, 30));
        let (rx_a, rx_b) = (submit(&runtime, 3, &a, 30), submit(&runtime, 4, &b, 30));
        let together = (
            rx_a.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
            rx_b.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
        );
        assert_nothing_missed(&model, "two sequences with filled tiers");
        let counters = runtime.snapshot().map(|s| s.counters);
        runtime.shutdown();
        if let Some(c) = counters {
            eprintln!(
                "RES {placement:?}: {} steps, {} mixed, {} rows",
                c.steps, c.mixed_steps, c.rows
            );
        }
        assert_eq!(
            together, alone,
            "{placement:?}: a sequence says something else next to another"
        );
    }
}

#[test]
fn a_request_that_gives_way_comes_back_with_the_same_answer() {
    if !enabled() {
        return;
    }
    // Two requests of 100 prompt tokens and 300 generated ones need four
    // pages each. The accounting charges a newcomer for its prompt and one
    // page of output at least and expects the output it was told to expect
    // (almost none), so both start in a pool of six pages, and when their
    // output grows one of them has to give way.
    let (a, b) = (prompt(100, 11), prompt(100, 12));
    for placement in placements() {
        let config =
            RuntimeConfig { output_ratio: 0.0, output_clip: 8, ..RuntimeConfig::default() };
        let (runtime, model) = start(4, placement, 6, config);
        warm(&model);
        let (rx_a, rx_b) = (submit(&runtime, 3, &a, 300), submit(&runtime, 4, &b, 300));
        let together = (
            rx_a.recv_timeout(Duration::from_secs(600)).unwrap().unwrap(),
            rx_b.recv_timeout(Duration::from_secs(600)).unwrap().unwrap(),
        );
        let counters = runtime.snapshot().map(|s| s.counters);
        let suspended = counters.as_ref().map_or(0, |c| c.requests_suspended);
        let alone = (ask(&runtime, 1, &a, 300), ask(&runtime, 2, &b, 300));
        assert_nothing_missed(&model, "requests with filled tiers");
        runtime.shutdown();
        eprintln!("RES {placement:?}: {suspended} requests gave way");
        assert!(suspended >= 1, "{placement:?}: nobody gave way: {counters:?}");
        assert_eq!(together, alone, "{placement:?}: a request that gave way says something else");
    }
}

#[test]
fn a_cancelled_request_frees_its_place_for_the_next() {
    if !enabled() {
        return;
    }
    let (a, b) = (prompt(30, 21), prompt(25, 22));
    for placement in placements() {
        let (runtime, model) = start(5, placement, 16, RuntimeConfig::default());
        warm(&model);
        let want = ask(&runtime, 1, &b, 20);
        let (tx, rx) = mpsc::channel();
        let sink = EventSink::new(move |event| {
            if let Event::Done { finish, .. } = event {
                let _ = tx.send(finish);
            }
            true
        });
        let words: Vec<String> = a.iter().map(|t| format!("t{t}")).collect();
        runtime
            .submit(
                GenerateRequest {
                    lora: None,
                    model: "made".into(),
                    prompt: Prompt::Text(words.join(" ")),
                    sampling: Sampling::default(),
                    max_tokens: Some(400),
                    stop: Vec::new(),
                    draft: true,
                    cache: true,
                    structure: None,
                    priority: 0,
                    id: RequestId(2),
                },
                sink,
            )
            .unwrap();
        std::thread::sleep(Duration::from_millis(200));
        runtime.cancel(RequestId(2));
        let finish = rx.recv_timeout(Duration::from_secs(60)).expect("the cancelled request ends");
        assert_eq!(format!("{finish:?}"), "Cancelled", "{placement:?}");
        // Its slot and its pages are free for the next request.
        assert_eq!(ask(&runtime, 3, &b, 20), want, "{placement:?}");
        runtime.shutdown();
    }
}

/// The tokens `prompt` and what a request wrote after it, as the CPU
/// reference of the model and of its MTP block see them: the residual
/// after the last layer of every cell, and the block's cells that follow.
struct Followed {
    tokens: Vec<u32>,
    trunk: Vec<f32>,
    wide: usize,
}

/// How the links of the MTP block's chains on the device came out against the CPU reference
/// ([`chains_against_the_reference`]): per link, how many were compared, how many are the
/// reference's draft, how many a near tie of it and how many neither; the first links that are
/// neither but read other blocks than the reference's at a near tie of the indexer's scores and
/// draft what the reference drafts from those (`flipped`), and the first links that are none of
/// these.
struct Judged {
    compared: [usize; 8],
    agreed: [usize; 8],
    tied: [usize; 8],
    far: [usize; 8],
    flipped: usize,
    wrong: Vec<String>,
}

/// How close the scores of two blocks that a row of the MTP block selects between may lie for the
/// device to order them the other way round, relative to the larger. The block starts from the
/// device's residual after the model's last layer, which differs from the reference's by up to
/// the bound of `qwen4exp_device` ([`LOGIT_ERROR`], relative RMS), and the indexer's scores of
/// the block's row move with it. With a chain at every step, the first links that drafted other
/// tokens than the reference had all read another block at such a gap: 4.1e-3 (cell 33 of
/// `prompt(21, 3)`), 1.6e-2 and 2.9e-2 (cells 329 and 325 of `prompt(300, 3)`), and the reference
/// with the two blocks swapped drafts the device's token there, 0.000 of the RMS behind
/// (2026-12-08; GitHub issues #171 and #266).
const SELECTION_DRIFT: f32 = 5e-2;

/// The cells the last row of a window of the MTP block read and the scores of its blocks.
#[derive(Default)]
struct Selection(Option<(Vec<u32>, Vec<f32>)>);

impl Observer for Selection {
    fn selection(&mut self, _layer: usize, _row: usize, cells: &[u32], scores: &[f32]) {
        self.0 = Some((cells.to_vec(), scores.to_vec()));
    }
}

/// The chains the MTP block of the made-up model `seed` made for a request that read `prompt`
/// and wrote `answer`, link by link against the CPU reference's block from the same cells: the
/// reference follows each chain's own drafts, and says of each link whether its draft is the
/// reference's most likely token there or a near tie of it ([`is_near_best`] at
/// [`MTP_LOGIT_ERROR`]); the first link of every chain must be, or else have read another block
/// than the reference at a near tie of the indexer's scores ([`SELECTION_DRIFT`]) and be the
/// reference's draft from that block. A made-up block has near ties that the device's arithmetic
/// flips, and a chain that took the other token goes on from it; a block that is wired wrongly
/// drafts tokens the reference ranks far down.
fn chains_against_the_reference(
    seed: u64,
    chains: &[ares_model::mixture::MtpDrafted],
    prompt: &[u32],
    answer: &[u32],
) -> Judged {
    chains_against_the_reference_at(&gguf_path(seed), &draft_path(seed), chains, prompt, answer)
}

/// [`chains_against_the_reference`] for the model file at `path` and the MTP block file at
/// `draft`, whose experts or file may differ from the default made-up one.
fn chains_against_the_reference_at(
    path: &std::path::Path,
    draft: &std::path::Path,
    chains: &[ares_model::mixture::MtpDrafted],
    prompt: &[u32],
    answer: &[u32],
) -> Judged {
    let gguf = Gguf::open(path).unwrap();
    let file = Gguf::open(draft).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let head = MtpWeights::load(&file, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let tokens: Vec<u32> = prompt.iter().chain(answer).copied().collect();
    let trunk = reference.window(&SequenceState::new(&c), &tokens, LogitRows::All).unwrap();
    // How far the model's own picks on the device are the reference's from
    // the same tokens: what near ties do to a made-up model.
    let arg_max = |row: &[f32]| {
        row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
    };
    let own = (prompt.len() - 1..tokens.len() - 1)
        .filter(|&i| arg_max(trunk.logits_of(i).unwrap()) == tokens[i + 1])
        .count();
    eprintln!("RES the model's own picks are the reference's in {own} of {}", answer.len());
    let f = Followed { tokens, trunk: trunk.trunk_out, wide: c.wide() };
    let cells = f.tokens.len() - 1;
    let follow = reference
        .draft_window(
            &head,
            &MtpState::new(),
            &f.trunk[..cells * f.wide],
            &f.tokens[1..],
            LogitRows::None,
        )
        .unwrap();
    let mut judged = Judged {
        compared: [0; 8],
        agreed: [0; 8],
        tied: [0; 8],
        far: [0; 8],
        flipped: 0,
        wrong: Vec::new(),
    };
    for chain in chains {
        // The window started at the newest token's cell; the chain's first
        // link is the cell before it.
        let newest = chain.position as usize - 1;
        if newest == 0 || newest >= f.tokens.len() || f.tokens[newest] != chain.token {
            continue;
        }
        let mut state = MtpState::new();
        reference.mtp_commit(&mut state, &follow, newest - 1).unwrap();
        let mut row = f.trunk[(newest - 1) * f.wide..newest * f.wide].to_vec();
        let mut token = chain.token;
        for (link, &got) in chain.drafts.iter().enumerate().take(8) {
            let mut seen = Selection::default();
            let window = reference
                .draft_window_observed(&head, &state, &row, &[token], LogitRows::All, &mut seen)
                .unwrap();
            let logits = window.logits_of(0).expect("the row has logits");
            let want = window.draft(0).expect("the row has logits");
            judged.compared[link] += 1;
            if got == want {
                judged.agreed[link] += 1;
            } else {
                let behind = behind_the_best(logits, got);
                eprintln!(
                    "RES a chain from cell {} drafts {got} at link {link} of {}, the reference \
                     {want}: {} against {}, {behind:.3} of the RMS behind",
                    newest - 1,
                    chain.drafts.len(),
                    logits[got as usize],
                    logits[want as usize],
                );
                match is_near_best(got, logits, MTP_LOGIT_ERROR) {
                    true => judged.tied[link] += 1,
                    false => judged.far[link] += 1,
                }
                // A later link starts from the block's own residual of the link before, on
                // the device and in the reference alike, so their difference grows from link
                // to link (link 5 of a chain once 0.136 of the RMS behind): the first links
                // are held to the near tie.
                if link == 0 && !is_near_best(got, logits, MTP_LOGIT_ERROR) {
                    // A row past the dense limit whose choice of blocks was a near tie reads
                    // other cells where the device's scores come out the other way round: its
                    // draft is then judged against the reference's from those cells.
                    let swaps = match &seen.0 {
                        Some((cells, scores)) => {
                            selection_near_ties(c.indexer.block, cells, scores, SELECTION_DRIFT)
                        }
                        None => Vec::new(),
                    };
                    let flipped = swaps.into_iter().find(|&(a, b)| {
                        let swapped = Reference::new(&c, &w).swap_blocks(c.n_layer, a, b);
                        let other = swapped
                            .draft_window(&head, &state, &row, &[token], LogitRows::All)
                            .unwrap();
                        is_near_best(got, other.logits_of(0).expect("logits"), MTP_LOGIT_ERROR)
                    });
                    if let Some((a, b)) = flipped {
                        eprintln!(
                            "RES a chain from cell {}: its first link read block {b} for block \
                             {a} of the reference, a near tie of the indexer's scores, and drafts \
                             what the reference drafts from it",
                            newest - 1
                        );
                        judged.flipped += 1;
                    } else {
                        judged.wrong.push(format!(
                            "a chain from cell {}: its first link drafts {got}, the reference \
                             {want}, {behind:.3} of the RMS behind",
                            newest - 1
                        ));
                    }
                }
            }
            // The chain goes on from its own draft, and the reference with it.
            reference.mtp_commit(&mut state, &window, 1).unwrap();
            (token, row) = (got, window.out);
        }
    }
    judged
}

/// The model drafts with its own MTP block in every placement, and the
/// block on the device drafts what the CPU reference's chain drafts from the
/// same cells: its input from the model's residual and the paired token, its
/// keys and values of the cells the model has passed, its experts through
/// the store, its own final mixer and the model's head, link after link.
#[test]
fn the_mtp_block_drafts_what_the_reference_drafts_in_every_placement() {
    if !enabled() {
        return;
    }
    for placement in placements() {
        let (runtime, model) = start_drafting_unpriced(1, placement, 16);
        drafts_what_the_reference_drafts(&format!("{placement:?}"), runtime, &model);
    }
}

/// [`the_mtp_block_drafts_what_the_reference_drafts_in_every_placement`] on one Vulkan device
/// (`ARES_TEST_VULKAN`): the block's kept rows of the embedding table in imported host memory
/// (`MixtureGpu::mapped_pinned`, `PinnedBuffer::for_device`), its keys and values, its experts
/// through the store, link after link against the reference's chain. The 35B's server test on
/// Vulkan holds only by the drafts it accepts, which a block that drafts wrongly for part of
/// its links passes (review of chunk F2).
#[test]
fn the_mtp_block_drafts_what_the_reference_drafts_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let config = RuntimeConfig { window_rows: 8, warm_up: false, ..RuntimeConfig::default() };
    let (runtime, model) = start_on(
        vec![device.clone()],
        &gguf_path(1),
        Some(&draft_path(1)),
        Placement::One,
        16,
        config,
        MAX_ROWS,
        Cache::On,
    );
    drafts_what_the_reference_drafts("Vulkan", runtime, &model);
}

/// The model in the file `files.0` and the MTP block in `files.1`, with the pages from `near` on
/// beyond VRAM when given, and a prompt read in a pass when `pass` says so (steps of 16 rows on
/// the parts' own scratch, passes of up to 512).
fn start_window_files_on<D: GpuDevice>(
    devices: Vec<D>,
    files: (&std::path::Path, &std::path::Path),
    placement: Placement,
    (near, pass): (Option<u32>, bool),
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    start_window_files_sized(devices, files, placement, (near, pass), None)
}

/// [`start_window_files_on`] with `slot_bytes` bytes of expert slots in VRAM per device when
/// given: the experts that have no slot are in the RAM tier, and every miss is uploaded.
fn start_window_files_sized<D: GpuDevice>(
    devices: Vec<D>,
    files: (&std::path::Path, &std::path::Path),
    placement: Placement,
    (near, pass): (Option<u32>, bool),
    slot_bytes: Option<u64>,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(files.0).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let pages = 16;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, if pass { 16 } else { MAX_ROWS });
    if pass {
        opts.pass_rows = 512;
        // Every miss uploaded: the CPU's 8-bit rows move a made-up model's near ties.
        opts.serve = Serve::Stream;
    }
    if slot_bytes.is_some() {
        opts.slot_bytes = slot_bytes;
        opts.reserve = None;
        opts.serve = Serve::Stream;
    }
    opts.part.near_pages = near;
    let inner = open_mixture(gguf, Some(files.1), &devices, opts, CELLS);
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    // Room for the tier of experts and the K and V beyond VRAM next to what the executor needs.
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    (runtime, inner)
}

/// The model of `runtime` answers a prompt drafting with its MTP block from a filled store, and
/// each link of the block's chains drafts what the reference's chain drafts from the same cells
/// (a near tie excepted). Shuts the runtime down.
fn drafts_what_the_reference_drafts<B: MixtureGpu>(
    what: &str,
    runtime: Runtime,
    model: &Mixture<B>,
) {
    warm(model);
    model.take_mtp_chains();
    let prompt = prompt(21, 3);
    let answer = ask(&runtime, 1, &prompt, 40);
    assert_nothing_missed(model, "an answer with drafts and filled tiers");
    let chains = model.take_mtp_chains();
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    let report = model.mtp_report().expect("the model has an MTP block");
    let times = model.mtp_times();
    runtime.shutdown();
    let Judged { compared, agreed, tied, far, flipped, wrong } =
        chains_against_the_reference(1, &chains, &prompt, &answer);
    eprintln!(
        "RES {what}: {} chains of {} links in all; against the reference per link {agreed:?} of \
         {compared:?}, {tied:?} near ties and {far:?} farther ({flipped} first links read \
         another block at a near tie); draft rows {}, accepted {}, rejected {}; the block on \
         part {}: weights {} B, pools {} B, buffers {} B; {:.2} ms a link",
        chains.len(),
        counters.model_draft_links,
        counters.draft_rows,
        counters.drafts_accepted,
        counters.drafts_rejected,
        report.index,
        report.weights,
        report.pools,
        report.buffers,
        times.chain_ms / times.links.max(1) as f64,
    );
    assert!(counters.model_draft_links > 0, "{what}: the block drafted nothing");
    // A made-up block is never right, and how often the policy asks it all the same depends on
    // the prices the steps measure on the day (one chain in most runs, 21 in one): each link is
    // judged where it parts from the reference, whatever the count.
    assert!(compared[0] >= 1, "{what}: no chain to compare");
    assert!(wrong.is_empty(), "{what}: first links that are no near tie: {wrong:#?}");
}

/// The block from a file of the fork's names (as the model's own MTP files on Hugging Face hold
/// it: its two input projections side by side, its norms as `1 + w`, gate and up in tensors of
/// their own, and the copies of the embedding and head of the self-contained variants) drafts
/// on the device what the reference drafts, in every placement. The reference's chains are the
/// packed file's, which are the same to the bit (`qwen4exp_mtp.rs`).
#[test]
fn the_mtp_block_of_a_file_of_the_forks_names_drafts_what_the_reference_drafts() {
    if !enabled() {
        return;
    }
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-1-draft-named.gguf");
    let named = model(1).draft_bytes_named(Some((GgmlType::IQ2_S, GgmlType::Q2_0)), true);
    std::fs::write(&path, named).expect("the test directory is writable");
    let prompt = prompt(21, 3);
    for placement in placements() {
        let config = RuntimeConfig { window_rows: 8, warm_up: false, ..RuntimeConfig::default() };
        let (runtime, model) =
            start_with(&gguf_path(1), Some(&path), placement, 16, config, MAX_ROWS, Cache::On);
        warm(&model);
        model.take_mtp_chains();
        let answer = ask(&runtime, 1, &prompt, 40);
        let chains = model.take_mtp_chains();
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        runtime.shutdown();
        let Judged { compared, agreed, flipped, wrong, .. } =
            chains_against_the_reference(1, &chains, &prompt, &answer);
        eprintln!(
            "RES {placement:?}, the fork's names: {} chains of {} links; against the reference \
             per link {agreed:?} of {compared:?} ({flipped} first links read another block at a \
             near tie)",
            chains.len(),
            counters.model_draft_links,
        );
        assert!(counters.model_draft_links > 0, "{placement:?}: the block drafted nothing");
        assert!(compared[0] >= 1, "{placement:?}: no chain to compare");
        assert!(wrong.is_empty(), "{placement:?}: first links that are no near tie: {wrong:#?}");
    }
}

/// What says the model's memory is free ([`Mixture::gone`]: the model, and its flow with the
/// slots of experts in VRAM and the RAM tier) says so only once the last thread that held it lets
/// go, on that thread, and the devices' memory is back by then. An unload counts what came back
/// after these, and the watches of the machine's and the devices' memory hold the flow a moment
/// after the runtime's last handle and the model have gone (GitHub issue #157): here another
/// thread holds the flow as such a look does ([`Mixture::hold_tiers`]).
#[test]
fn the_models_memory_is_back_when_its_watches_say_it_is_gone() {
    if !enabled() {
        return;
    }
    let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
    for placement in placements() {
        let probe = open_devices(placement);
        let free = || -> Vec<u64> { probe.iter().map(|d| d.mem_info().unwrap().free).collect() };
        let config = RuntimeConfig { window_rows: 8, warm_up: false, ..RuntimeConfig::default() };
        let (runtime, model) =
            start_with(&gguf_path(1), None, placement, 16, config, MAX_ROWS, Cache::On);
        warm(&model);
        ask(&runtime, 1, &prompt(21, 3), 8);
        let watches = model.gone();
        let names: Vec<&str> = watches.iter().map(|(what, _)| *what).collect();
        assert_eq!(names, ["the model", "the tiers of experts"], "{placement:?}");
        let tiers = model.hold_tiers().expect("the parts are open");
        runtime.shutdown();
        drop(runtime);
        // Another thread holds the flow a moment after the runtime's last handle and the model
        // have gone, as a look of the watches of the memory does.
        let lets_go = std::time::Instant::now() + Duration::from_millis(500);
        let holder = std::thread::Builder::new()
            .name("holder".into())
            .spawn(move || {
                std::thread::sleep(lets_go.saturating_duration_since(std::time::Instant::now()));
                drop(tiers);
            })
            .unwrap();
        drop(model);
        let (model_went, tiers_went) = (&watches[0].1, &watches[1].1);
        let went = model_went.wait(Duration::ZERO).expect("the model went with its last handle");
        assert_ne!(went.thread, "holder", "{placement:?}");
        assert_eq!(
            tiers_went.wait(Duration::ZERO),
            None,
            "{placement:?}: the holder has the tiers"
        );
        let held = free();
        let dropped = tiers_went
            .wait(Duration::from_secs(30))
            .unwrap_or_else(|| panic!("{placement:?}: the tiers are still held"));
        let back = free();
        // The watch of the devices' memory may be at a look of its own just then: it lets go last.
        assert!(
            ["holder", "ares-vram"].contains(&dropped.thread.as_str()),
            "{placement:?}: {}",
            dropped.thread
        );
        assert!(dropped.at >= lets_go, "{placement:?}: the tiers went before they were let go");
        holder.join().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let later = free();
        for d in 0..probe.len() {
            eprintln!(
                "RES {placement:?}, device {d}: {:.1} MiB came back when the watch said the tiers \
                 went, {:.1} MiB later",
                mib(back[d].saturating_sub(held[d])),
                mib(later[d].saturating_sub(back[d]))
            );
            assert!(back[d] > held[d], "{placement:?}, device {d}: nothing came back");
            assert!(
                later[d] <= back[d] + (2 << 20),
                "{placement:?}, device {d}: {:.1} MiB came back after the watch said the tiers \
                 went",
                mib(later[d] - back[d])
            );
        }
    }
}

/// A request of the made-up model seed 1 with its MTP block, a chain made at every step
/// ([`Runtime::measure_drafts`], so that the count does not depend on the prices the steps measure
/// on the day), every miss uploaded: its prompt `prompt(300, 3)` read layer by layer in a pass of
/// up to `pass_rows` rows, or in steps of the own rows (0), and 40 tokens written.
struct EveryStep {
    judged: Judged,
    loans: u64,
    rows: u32,
}

fn chains_at_every_step(placement: Placement, pass_rows: u32) -> EveryStep {
    chains_at_every_step_on(open_devices(placement), placement, pass_rows, 16, None)
}

/// [`chains_at_every_step`] on `devices` of any backend, the ones `placement` names, with steps
/// of `own` rows in the parts' own scratch, and the K and V of the pages from `near` on in host
/// memory when given.
fn chains_at_every_step_on<D: GpuDevice>(
    devices: Vec<D>,
    placement: Placement,
    pass_rows: u32,
    own: u32,
    near: Option<u32>,
) -> EveryStep
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let prompt = prompt(300, 3);
    let gguf = Gguf::open(gguf_path(1)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, 16, MAX_ROWS, own);
    opts.pass_rows = pass_rows;
    opts.part.near_pages = near;
    // Every miss uploaded: which ones the CPU would take depends on the times it measures, and
    // its 8-bit rows move a made-up model's near ties.
    opts.serve = Serve::Stream;
    let inner = open_mixture(gguf, Some(&draft_path(1)), &devices, opts, CELLS);
    let model = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let wrapped: Arc<dyn Model> = Arc::new(made(&model, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*wrapped);
    // Room for the tier of experts and the K and V beyond VRAM next to what the executor needs.
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&model);
    runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
    model.take_mtp_chains();
    let answer = ask(&runtime, 1, &prompt, 40);
    let chains = model.take_mtp_chains();
    let loans = model.take_store_stats().expect("the parts are open").scratch_loans;
    let rows = model.max_rows();
    runtime.shutdown();
    let judged = chains_against_the_reference(1, &chains, &prompt, &answer);
    eprintln!(
        "MTP-PASS {placement:?}, {}: {} chains; against the reference per link {:?} of {:?}, {:?} \
         near ties and {:?} farther",
        if pass_rows > 0 {
            format!("a pass of up to {rows} rows, {loans} loans")
        } else {
            "steps".to_owned()
        },
        chains.len(),
        judged.agreed,
        judged.compared,
        judged.tied,
        judged.far,
    );
    EveryStep { judged, loans, rows }
}

/// The share of the links of all chains whose drafts are the reference's.
fn agreeing(judged: &Judged) -> f64 {
    judged.agreed.iter().sum::<usize>() as f64 / judged.compared.iter().sum::<usize>().max(1) as f64
}

/// The MTP block follows a prompt read layer by layer micro-batch by micro-batch, after the
/// pass (its last micro-batch at the next step's start, from the residual the pass copies to
/// the own scratch): its chains after the prompt agree with the reference's in as large a share of
/// their links as after the same prompt read in steps of the own rows, in every placement. With both
/// devices on every layer the worker's shares of the last layer's output once crossed in the
/// mixer's one buffer for them, and the block followed a mix of two micro-batches' rows: its
/// chains agreed in about 0.71 of their links after a pass against 0.85 after steps, from run to
/// run another count (GitHub issue #72; since the fix 0.85 to 0.89 either way).
///
/// The share, not the count: a draft that is accepted saves a step and its chain, so a run makes
/// 37 chains or 38 depending on the device's near ties, which moves the count by up to 4 links.
/// Which first links part from the reference farther than a near tie is not compared here: a few
/// read another block than the reference's at a near tie of the indexer's scores, whatever read
/// the prompt, which `the_mtp_blocks_first_links_are_near_ties_with_a_chain_at_every_step`
/// checks.
#[test]
fn the_mtp_block_follows_a_prompt_read_layer_by_layer() {
    if !enabled() {
        return;
    }
    // In 30 runs of every placement (2026-12-04) the share after a pass lay at most 0.03 below
    // the one after steps; the crossed shares cost 0.10 to 0.15.
    const SLACK: f64 = 0.05;
    for placement in placements() {
        let stepped = chains_at_every_step(placement, 0);
        let passed = chains_at_every_step(placement, 512);
        assert!(passed.rows > 16 && passed.loans >= 1, "{placement:?}: no pass ran");
        assert!(passed.judged.compared[0] >= 20, "{placement:?}: too few chains to compare");
        let (after_pass, after_steps) = (agreeing(&passed.judged), agreeing(&stepped.judged));
        eprintln!(
            "RES {placement:?}: links agreeing {after_pass:.3} after a pass, {after_steps:.3} \
             after steps"
        );
        assert!(
            after_pass + SLACK >= after_steps,
            "{placement:?}: after the pass {after_pass:.3} of the chains' links agree with the \
             reference, after steps {after_steps:.3}"
        );
    }
}

/// [`the_mtp_block_follows_a_prompt_read_layer_by_layer`] on one Vulkan device
/// (`ARES_TEST_VULKAN`), with micro-batches of 16 rows, which the block follows on the decode
/// kernels, and of 128, which it follows sixteen rows a launch, the second also with the K and V
/// of every page but the first in host memory. After steps of as many rows as after a pass: a
/// chain drafts as well as after steps of 16.
#[test]
fn the_mtp_block_follows_a_prompt_read_layer_by_layer_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    const SLACK: f64 = 0.05;
    let run = |pass_rows, own, near| {
        chains_at_every_step_on(vec![device.clone()], Placement::One, pass_rows, own, near)
    };
    let expected = agreeing(&run(0, 16, None).judged);
    for (pass_rows, own, near) in
        [(512, 16, None), (0, 128, None), (512, 128, None), (512, 128, Some(1))]
    {
        let EveryStep { judged, loans, .. } = run(pass_rows, own, near);
        let what = format!("Vulkan, a pass of {pass_rows}, own rows {own}, near pages {near:?}");
        let share = agreeing(&judged);
        eprintln!("RES {what}: links agreeing {share:.3}, {expected:.3} after steps of 16");
        assert!(pass_rows == 0 || loans >= 1, "{what}: no pass ran");
        assert!(judged.compared[0] >= 20, "{what}: too few chains to compare");
        assert!(share + SLACK >= expected, "{what}: {share:.3} of the links agree");
    }
}

/// A prompt read alone in a pass beside the MTP block, in a store with the CPU half: the pass's
/// loan takes the block's slots before the model's, the block drafts nothing while the loan
/// holds them, and once they are back its chains draft again; the drafts change no token of the
/// reply ([`assert_drafts_change_no_token`]), in every placement (#192).
#[test]
fn a_pass_takes_the_mtp_blocks_slots_first_and_drafts_change_no_token() {
    if !enabled() {
        return;
    }
    let prompt = prompt(300, 3);
    for placement in placements() {
        let run = |draft: bool| {
            let devices = open_devices(placement);
            let gguf = Gguf::open(gguf_path(1)).unwrap();
            let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
            let mut opts = options(placement, n_layer, 16, MAX_ROWS, 16);
            opts.pass_rows = 512;
            // Every miss on the CPU: the measured choice goes by the times of the day and parts
            // the answers sooner, for reasons that are not the drafts.
            opts.serve = Serve::Cpu;
            let inner =
                open_mixture(gguf, draft.then(|| draft_path(1)).as_deref(), &devices, opts, CELLS);
            let model = Arc::new(inner);
            let config = RuntimeConfig {
                pages: 16,
                cells_per_page: 128,
                max_slots: SLOTS,
                window_rows: 8,
                warm_up: false,
                ..RuntimeConfig::default()
            };
            let wrapped: Arc<dyn Model> = Arc::new(made(&model, Cache::On));
            let mut gpu = GpuConfig::new(&config, &*wrapped);
            gpu.ram_limit += 256 << 20;
            gpu.vram_headroom = 512 << 20;
            let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("it starts");
            pages_are_planned(&model);
            if draft {
                runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
            }
            model.take_mtp_chains();
            let (answer, _) = ask_sampled(&runtime, 1, &prompt, 40, Sampling::default(), draft);
            let chains = model.take_mtp_chains();
            let stats = model.take_store_stats().expect("the parts are open");
            runtime.shutdown();
            (answer, chains, stats)
        };
        let (plain, _, _) = run(false);
        let (drafted, chains, stats) = run(true);
        eprintln!(
            "RES {placement:?}: {} loans, {} of the block's slots lent, {} chains",
            stats.scratch_loans,
            stats.drafter_slots_lent,
            chains.len()
        );
        assert!(stats.scratch_loans >= 1, "{placement:?}: no pass ran");
        assert!(stats.drafter_slots_lent > 0, "{placement:?}: the loan took none of the block's");
        assert!(chains.len() >= 20, "{placement:?}: the block drafts after the pass");
        let what = format!("{placement:?}");
        let answers = (&plain[..], &drafted[..]);
        let along = assert_drafts_change_no_token(&what, &gguf_path(1), &prompt, answers, &chains);
        assert!(along > 0, "{placement:?}: no chain drafted along the answer");
    }
}

/// What [`beside_a_pass`] saw: the answers to the long prompt (when there was one) and to the
/// short one, the chains of the MTP block, and what the store and the conductor counted.
struct Beside {
    long: Option<Said>,
    short: Said,
    chains: Vec<MtpDrafted>,
    stats: ares_runtime::expert_store::StoreStats,
    paused: u64,
    /// The most rows of a prompt that one pass reads: what the devices can lend for.
    pass_rows: usize,
}

/// A short request that writes 120 tokens, alone or beside another's prompt: the long prompt
/// comes first and is read alone in a pass; the short request comes 5 ms later, the pass pauses
/// for it, and then goes on in pieces of a millisecond (`piece_ms`) with the short one's steps
/// between them. With the MTP block when `draft`; the misses are served as `serve` says.
///
/// On a busy machine the 5 ms may pass before the conductor has begun the pass: it then has both
/// requests at once and reads them in steps. That is another scene, so it is set up again, twice
/// at most.
fn beside_a_pass(
    placement: Placement,
    serve: Serve,
    draft: bool,
    long: Option<&[u32]>,
    short: &[u32],
) -> Beside {
    let run = || beside_a_pass_once(placement, serve, draft, long, short);
    let missed = |run: &Beside| long.is_some() && (run.stats.scratch_loans == 0 || run.paused == 0);
    let mut last = run();
    for _ in 0..2 {
        if missed(&last) {
            eprintln!("RES {placement:?}: the short request met no pass, once more");
            last = run();
        }
    }
    last
}

/// One run of [`beside_a_pass`], whatever became of its scene.
fn beside_a_pass_once(
    placement: Placement,
    serve: Serve,
    draft: bool,
    long: Option<&[u32]>,
    short: &[u32],
) -> Beside {
    let devices = open_devices(placement);
    let gguf = Gguf::open(gguf_path(1)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, 16, MAX_ROWS, 16);
    opts.pass_rows = 512;
    opts.serve = serve;
    let inner = open_mixture(gguf, draft.then(|| draft_path(1)).as_deref(), &devices, opts, CELLS);
    let model = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        warm_up: false,
        piece_ms: 1.0,
        ..RuntimeConfig::default()
    };
    let wrapped: Arc<dyn Model> = Arc::new(made(&model, Cache::Off));
    let mut gpu = GpuConfig::new(&config, &*wrapped);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("it starts");
    pages_are_planned(&model);
    if draft {
        runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
    }
    let read = long.map(|long| {
        let read = submit_sampled(&runtime, 1, long, 8, probed(), draft);
        std::thread::sleep(Duration::from_millis(5));
        read
    });
    let written = submit_sampled(&runtime, 2, short, 120, probed(), draft);
    let wait = |rx: mpsc::Receiver<Result<Said, String>>| {
        rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
    };
    let (long, short) = (read.map(wait), wait(written));
    let chains = model.take_mtp_chains();
    let stats = model.take_store_stats().expect("the parts are open");
    let paused = runtime.snapshot().expect("the runtime is running").counters.steps_paused;
    let pass_rows = model.max_rows() as usize;
    runtime.shutdown();
    Beside { long, short, chains, stats, paused, pass_rows }
}

/// A sequence that generates with the MTP block while another's prompt is read in a pass beside
/// it ([`beside_a_pass`]), whose loan takes the block's slots. While the loan holds
/// the block's slots the model says its drafters are paused (`Flow::drafter_lent`,
/// `Model::drafters_paused`), so no step that only drafts begins (`StoreStats::drafting_on_loan`:
/// its links would find none of the block's experts and every draft would be rejected); once
/// the loan is back the block drafts again, and the drafts change no token of the replies
/// ([`assert_drafts_change_no_token`]), in every placement (#192, review 1).
#[test]
fn a_sequence_beside_a_pass_drafts_with_the_mtp_block_only_while_its_slots_are_not_lent() {
    if !enabled() {
        return;
    }
    let long = prompt(300, 3);
    let short = prompt(12, 8);
    for placement in placements() {
        // Every miss on the CPU: the measured choice goes by the times of the day, and a loan
        // takes the block's slots only in a store with the CPU half.
        let plain = beside_a_pass(placement, Serve::Cpu, false, Some(&long), &short);
        let drafted = beside_a_pass(placement, Serve::Cpu, true, Some(&long), &short);
        let (chains, stats, paused) = (&drafted.chains, &drafted.stats, drafted.paused);
        // The short request's chains: those of the slot with the most.
        let slot =
            (0..SLOTS).max_by_key(|s| chains.iter().filter(|c| c.slot == *s).count()).unwrap_or(0);
        let first = chains.iter().filter(|c| c.slot == slot).map(|c| c.position).min();
        eprintln!(
            "RES {placement:?}: {} loans, {} of the block's slots lent, {paused} steps paused, \
             {} steps that only drafted on the loan; {} chains, the short request's first from \
             cell {first:?}",
            stats.scratch_loans,
            stats.drafter_slots_lent,
            stats.drafting_on_loan,
            chains.len(),
        );
        assert!(stats.scratch_loans >= 1, "{placement:?}: no pass ran");
        assert!(stats.drafter_slots_lent > 0, "{placement:?}: the loan took none of the block's");
        assert!(paused >= 1, "{placement:?}: the pass never paused for the short request");
        assert_eq!(
            stats.drafting_on_loan, 0,
            "{placement:?}: the block drafted while the loan held its slots"
        );
        assert!(first.is_some(), "{placement:?}: the block drafts nothing after the loan");
        let what = format!("{placement:?}, the long prompt");
        let read = |run: &Beside| run.long.as_ref().expect("an answer to it").0.clone();
        let answers = (&read(&plain)[..], &read(&drafted)[..]);
        assert_drafts_change_no_token(&what, &gguf_path(1), &long, answers, chains);
        let what = format!("{placement:?}, the short one");
        let answers = (&plain.short.0[..], &drafted.short.0[..]);
        let along = assert_drafts_change_no_token(&what, &gguf_path(1), &short, answers, chains);
        assert!(along > 0, "{placement:?}: no chain drafted along the answer");
    }
}

/// Drafts of the MTP block beside a pass that pauses and goes on ([`beside_a_pass`]) leave an
/// answer the bits it has alone and without drafts, in every placement: the probabilities of the
/// 8 most likely tokens of each of its 120 rows are the same to the bit. Every draft that is
/// rejected (nearly all of a made-up block's) is taken back, then, from the keys and values, the
/// recurrent state, the indexer's keys and the n-gram history, and no row reads what the pass
/// left.
///
/// What would round otherwise is kept out. Every miss is uploaded, so the device computes every
/// expert, wherever it lay. One pass reads the long prompt whole: rows that did not fit in it
/// would be read in steps that the short request's rows ride in, sixteen rows on the many-row
/// kernels, 3e-3 from what those rows are alone.
#[test]
fn drafts_beside_a_pass_leave_the_bits_of_an_answer_written_alone() {
    if !enabled() {
        return;
    }
    let short = prompt(12, 8);
    for placement in placements() {
        let run = |draft, long| beside_a_pass(placement, Serve::Stream, draft, long, &short);
        let (alone, drafted) = (run(false, None), run(true, None));
        let mut long = prompt(300, 3);
        long.truncate(alone.pass_rows.min(drafted.pass_rows));
        assert!(long.len() > 64, "{placement:?}: a pass of {} rows", long.len());
        let (beside, both) = (run(false, Some(&long)), run(true, Some(&long)));
        let bits = |said: &Said| -> Vec<Vec<(u32, u32)>> {
            let row = |p: &TokenProbs| {
                p.alternatives.iter().map(|t| (t.token, t.logprob.to_bits())).collect()
            };
            said.1.iter().map(row).collect()
        };
        let want = bits(&alone.short);
        assert_eq!(want.len(), 120, "{placement:?}: a row of each token");
        for (what, run) in [("beside", &beside), ("drafted", &drafted), ("drafted beside", &both)] {
            let (stats, chains) = (&run.stats, run.chains.len());
            eprintln!(
                "RES {placement:?}, {what} a pass of {} rows: {} loans, {} steps paused, \
                 {chains} chains",
                long.len(),
                stats.scratch_loans,
                run.paused
            );
            if run.long.is_some() {
                assert!(stats.scratch_loans >= 1, "{placement:?}, {what}: no pass ran");
                assert!(run.paused >= 1, "{placement:?}, {what}: the pass never paused");
            }
            assert_eq!(chains >= 20, what != "beside", "{placement:?}, {what}: {chains} chains");
            let got = bits(&run.short);
            let parted = want.iter().zip(&got).position(|(a, b)| a != b);
            assert_eq!(parted, None, "{placement:?}, {what}: the first row with other bits");
            assert_eq!(run.short.0, alone.short.0, "{placement:?}, {what}: the tokens");
        }
    }
}

/// A row of the made-up model that chooses its cells at a near tie of the indexer's scores
/// decides between two tokens far apart, with no draft and no device (on the host): the 33rd
/// token after `prompt(12, 8)` is 66 by the exact reference and 55 by the one rounding as the
/// kernels do, each far behind the other's, and the exact reference with the two blocks swapped
/// has 55 too. So two runs of a device may part there, and
/// [`assert_drafts_change_no_token`] takes either (until 2026-12-26 it took a token with drafts
/// only at a near tie of the exact reference or of the device's own run without them, and failed
/// about one run in five).
#[test]
fn the_block_a_row_reads_at_a_near_tie_decides_its_token_without_any_draft() {
    let written = [
        32, 70, 31, 59, 36, 70, 13, 6, 36, 70, 2, 2, 56, 1, 24, 60, 20, 36, 50, 36, 89, 89, 40, 2,
        2, 39, 90, 39, 75, 79, 35, 41,
    ];
    let (exact_token, rounded_token) = (66, 55);
    // A file of its own: a run on the GPUs may have [`gguf_path`]'s mapped meanwhile.
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-near-tie.gguf");
    std::fs::write(&path, model(1).bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0))
        .expect("the test directory is writable");
    let short = prompt(12, 8);
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let all: Vec<u32> = short.iter().chain(&written).copied().collect();
    let behind = |reference: Reference<'_, '_>, seen: &mut dyn Observer| {
        let window = reference
            .window_observed(&SequenceState::new(&c), &all, LogitRows::Last, seen)
            .unwrap();
        let logits = window.logits_of(all.len() - 1).unwrap();
        [exact_token, rounded_token].map(|token| behind_the_best(logits, token))
    };
    let mut seen = ares_model::qwen4exp::reference::Recorder::default();
    let exact = behind(Reference::new(&c, &w), &mut seen);
    let rounding = Reference::new(&c, &w).round_activations(&RoundedPart::ALL);
    let rounded = behind(rounding, &mut ());
    assert!(exact[0] == 0.0 && exact[1] > 0.4, "exact: {exact:?}");
    assert!(rounded[1] == 0.0 && rounded[0] > 0.2, "rounding as the kernels do: {rounded:?}");
    // The last row's choice in the first attention layer is the near tie.
    let layer = (0..c.n_layer).find(|l| c.is_attention(*l)).expect("an attention layer");
    let (cells, scores) = &seen.selection[&(layer, all.len() - 1)];
    let ties = selection_near_ties(c.indexer.block, cells, scores, 1e-2);
    let &(a, b) = ties.first().expect("a choice between blocks whose scores nearly tie");
    let swapped = behind(Reference::new(&c, &w).swap_blocks(layer, a, b), &mut ());
    assert!(swapped[1] == 0.0 && swapped[0] > 0.2, "blocks {a} and {b} swapped: {swapped:?}");
    // Both answers pass the judge of a parting, and a token that is neither's does not.
    let answer = |token: u32| -> Vec<u32> { written.iter().copied().chain([token]).collect() };
    let (plain, drafted) = (answer(exact_token), answer(rounded_token));
    assert_drafts_change_no_token("the near tie", &path, &short, (&plain, &drafted), &[]);
    let wrong = judge("a wrong token", &path, &short, &answer(short[0]), true).unwrap_err();
    assert!(wrong.contains("a wrong token: token 32"), "{wrong}");
}

/// A sequence that writes with the MTP block beside another's prompt, on one Vulkan device
/// (`ARES_TEST_VULKAN`), in both ways the engine reads that prompt. In a pass (the prompt came
/// first): the pass pauses for the short request and goes on in pieces of a millisecond with its
/// steps between them, and nothing drafts while the loan holds the block's slots, as
/// [`a_sequence_beside_a_pass_drafts_with_the_mtp_block_only_while_its_slots_are_not_lent`] has it
/// on CUDA. In wide steps (the short request came first): a row that writes shares its step with
/// rows of the prompt. Both answers are the reference's up to near ties; how many chains draft
/// within them is not asked (#158).
#[test]
fn a_sequence_beside_a_long_prompt_answers_as_the_reference_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let (long, short) = (prompt(300, 3), prompt(12, 8));
    let path = gguf_path(1);
    for pass in [true, false] {
        let gguf = Gguf::open(&path).unwrap();
        let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
        let own = if pass { 16 } else { WIDE_ROWS };
        let mut opts = options(Placement::One, n_layer, 16, MAX_ROWS, own);
        opts.pass_rows = if pass { 512 } else { 0 };
        // A loan takes the block's slots only in a store with the CPU half.
        opts.serve = if pass { Serve::Cpu } else { Serve::Stream };
        let devices = vec![device.clone()];
        let inner = open_mixture(gguf, Some(&draft_path(1)), &devices, opts, CELLS);
        let model = Arc::new(inner);
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            window_rows: 8,
            warm_up: false,
            piece_ms: if pass { 1.0 } else { RuntimeConfig::default().piece_ms },
            ..RuntimeConfig::default()
        };
        let wrapped: Arc<dyn Model> = Arc::new(made(&model, Cache::Off));
        let mut gpu = GpuConfig::new(&config, &*wrapped);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("it starts");
        pages_are_planned(&model);
        runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
        let wait = |rx: mpsc::Receiver<Result<Vec<u32>, String>>| {
            rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
        };
        let (read, written) = if pass {
            let (read, _) = submit_timed(&runtime, 1, &long, 8);
            std::thread::sleep(Duration::from_millis(5));
            let written = submit(&runtime, 2, &short, 120);
            (wait(read), wait(written))
        } else {
            let (written, first) = submit_timed(&runtime, 2, &short, 120);
            while first.lock().unwrap().is_none() {
                std::thread::sleep(Duration::from_millis(1));
            }
            let read = submit(&runtime, 1, &long, 8);
            (wait(read), wait(written))
        };
        let chains = model.take_mtp_chains();
        let stats = model.take_store_stats().expect("the parts are open");
        let wide = model.wide_stats().expect("the parts are open");
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        runtime.shutdown();
        let what = if pass { "Vulkan, beside a pass" } else { "Vulkan, in wide steps" };
        eprintln!(
            "RES {what}: {} loans, {} of the block's slots lent, {} steps paused, {} steps that \
             only drafted on the loan, {} mixed steps, {} layers in wide steps, {} chains",
            stats.scratch_loans,
            stats.drafter_slots_lent,
            counters.steps_paused,
            stats.drafting_on_loan,
            counters.mixed_steps,
            wide.layers,
            chains.len(),
        );
        assert!(!chains.is_empty(), "{what}: the block drafted nothing");
        if pass {
            assert!(stats.scratch_loans >= 1, "{what}: no pass ran");
            assert!(stats.drafter_slots_lent > 0, "{what}: the loan took none of the block's");
            assert!(counters.steps_paused >= 1, "{what}: the pass never paused");
            assert_eq!(stats.drafting_on_loan, 0, "{what}: the block drafted on the loan");
        } else {
            assert!(counters.mixed_steps >= 1, "{what}: no step had rows of both");
            assert!(wide.layers > 0, "{what}: no wide step ran");
        }
        assert_near_the_reference_after_drift(&format!("{what}, long"), &path, &long, &read);
        assert_near_the_reference_after_drift(&format!("{what}, short"), &path, &short, &written);
    }
}

/// With a chain made at every step, the made-up block's first links are the reference's drafts
/// or near ties of them, in every placement, except where the block's row read another block than
/// the reference's at a near tie of the indexer's scores and drafts what the reference drafts
/// from that block ([`SELECTION_DRIFT`]). The first links from cells 325 and 329 here part
/// from the reference's 0.62 and 0.77 of the RMS behind: both are such rows (GitHub issue #171,
/// 2026-12-08), and the reference with the two blocks swapped drafts their tokens. Such rows are
/// few: at most an eighth of the chains.
///
/// A few are neither (most likely the trunk's row had parted from the reference's before the block
/// read it; not looked into): over twelve prompts of 300 tokens on the RTX 4070, alone and with
/// the RTX 3060, 12 of 905 first links and at most two of a prompt's 38, and with other kernels of
/// the mixers 3 of 906 (2026-12-26). At most a sixteenth of the chains may do so, and three
/// quarters of the first links must be the reference's own drafts (at least 0.79 were).
#[test]
fn the_mtp_blocks_first_links_are_near_ties_with_a_chain_at_every_step() {
    if !enabled() {
        return;
    }
    for placement in placements() {
        let EveryStep { judged, .. } = chains_at_every_step(placement, 0);
        assert!(judged.compared[0] >= 20, "{placement:?}: too few chains to compare");
        let wrong = &judged.wrong;
        assert!(
            wrong.len() * 16 <= judged.compared[0],
            "{placement:?}: first links that are no near tie: {wrong:#?}"
        );
        assert!(
            judged.agreed[0] * 4 >= judged.compared[0] * 3,
            "{placement:?}: {} of {} first links are the reference's",
            judged.agreed[0],
            judged.compared[0]
        );
        assert!(
            judged.flipped * 8 <= judged.compared[0],
            "{placement:?}: {} of {} first links read another block",
            judged.flipped,
            judged.compared[0]
        );
    }
}

/// The MTP block follows a prompt read in wide steps whose slices start at
/// cells where its launches do not (in the engine a hit in the
/// prompt cache leaves such a cell: the first tokens of a chat). Each launch
/// decides which of its rows write once the launches before it have given
/// the tiles they write exact slots: every cell of the prompt gets the
/// block's keys and values, the block's chains draft what the reference's
/// draft from the same cells, and no row writes into a converted entry (which
/// ended the request with "writing K and V reported status 0x4" before).
#[test]
fn the_mtp_block_follows_wide_steps_that_start_at_any_cell() {
    if !enabled() {
        return;
    }
    for placement in placements() {
        let (runtime, model) = start_drafting_unpriced_rows(1, placement, 16, SLICE);
        the_block_follows_slices(&format!("{placement:?}"), runtime, &model);
    }
}

/// [`the_mtp_block_follows_wide_steps_that_start_at_any_cell`] on one Vulkan device
/// (`ARES_TEST_VULKAN`): the block has a wide state of its own there too, whose launches of 24
/// rows write its keys and values in 4 bits and project the residual on the tile kernels.
#[test]
fn the_mtp_block_follows_wide_steps_that_start_at_any_cell_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let config = RuntimeConfig { window_rows: 8, warm_up: false, ..RuntimeConfig::default() };
    let (runtime, model) = start_on(
        vec![device.clone()],
        &gguf_path(1),
        Some(&draft_path(1)),
        Placement::One,
        16,
        config,
        SLICE,
        Cache::On,
    );
    the_block_follows_slices("Vulkan", runtime, &model);
}

/// The rows of a slice of [`the_block_follows_slices`]: the second starts at cell 196, its rows
/// cross the tiles at 256 and at 384 in the middle of launches.
const SLICE: u32 = 196;

/// The model of `runtime`, whose steps have [`SLICE`] rows, reads a prompt of 420 tokens and
/// drafts with its MTP block, which writes every cell of the prompt in launches of an eighth of
/// those rows; its chains draft what the reference's draft. Shuts the runtime down.
fn the_block_follows_slices<B: MixtureGpu>(what: &str, runtime: Runtime, model: &Mixture<B>) {
    let prompt = prompt(420, 9);
    warm(model);
    model.take_mtp_chains();
    let rx = submit(&runtime, 1, &prompt, 24);
    let answer = rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time");
    let chains = model.take_mtp_chains();
    let times = model.mtp_times();
    let report = model.mtp_report().expect("the model has an MTP block");
    runtime.shutdown();
    let answer = answer.unwrap_or_else(|e| panic!("{what}: the request failed: {e}"));
    let Judged { compared, agreed, tied, far, flipped, wrong } =
        chains_against_the_reference(1, &chains, &prompt, &answer);
    eprintln!(
        "RES {what}: {} chains; against the reference per link {agreed:?} of {compared:?}, \
         {tied:?} near ties and {far:?} farther ({flipped} first links read another block at a \
         near tie); {} rows only wrote keys, following took {} launches of up to {} rows",
        chains.len(),
        times.key_rows,
        times.follow_launches,
        report.key_rows,
    );
    assert_eq!(report.key_rows, SLICE / 8, "{what}");
    assert!(times.key_rows as usize >= prompt.len() - 1, "{what}: {times:?}");
    // Launches of an eighth of the steps' rows (24 here), not of eight rows: the
    // slices of the prompt take about twenty, a generated step's rows one, and all of
    // them fewer than launches of eight rows took for the prompt alone.
    assert!(times.follow_launches < prompt.len() as u64 / 8, "{what}: {times:?}");
    assert!(compared[0] >= 1, "{what}: no chain to compare");
    assert!(wrong.is_empty(), "{what}: first links that are no near tie: {wrong:#?}");
}

/// Drafts change no token: with the MTP block a reply is what it is
/// without, greedy and sampled with a seed, in every placement. The made-up
/// block guesses badly, so most of its drafts are rejected and rolled back;
/// the text repeats and the request is asked again, so that the n-gram drafter in
/// earlier text joins and has drafts that are accepted, which the block then
/// has to follow. Two sequences that share their steps write what each
/// writes alone up to a near tie, with drafts and without.
#[test]
fn drafts_change_no_token_in_any_placement() {
    if !enabled() {
        return;
    }
    let mut repeats = prompt(12, 5);
    repeats.extend_from_within(..);
    repeats.extend_from_within(..12);
    let other = prompt(23, 8);
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let seeded = Sampling { temperature: Some(0.9), seed: Some(11), ..Sampling::default() };
    let mut failures = Vec::new();
    for placement in placements() {
        // Without the block.
        let (runtime, model) = start(2, placement, 16, RuntimeConfig::default());
        warm(&model);
        let plain = ask(&runtime, 1, &repeats, 120);
        let plain_other = ask(&runtime, 2, &other, 60);
        let (plain_seeded, _) = ask_sampled(&runtime, 3, &repeats, 60, seeded.clone(), true);
        // Two sequences that share their steps, still without drafts: what a
        // sequence says next to another one is its own text up to near ties
        // (a row's sums are not the same bits in every shape of step, and a
        // made-up model amplifies the difference).
        let (rx_a, rx_b) = (submit(&runtime, 4, &repeats, 120), submit(&runtime, 5, &other, 60));
        let plain_together = (
            rx_a.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
            rx_b.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
        );
        // The same two, alone and together, with the device's own probabilities: where the
        // replies part, they show how far apart the device has the two tokens (printed for the
        // owner, who decides how near a tie must be; see the judgment below).
        let probed = Sampling {
            logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
            ..Sampling::default()
        };
        let alone_probs = [
            ask_sampled(&runtime, 7, &repeats, 120, probed.clone(), false),
            ask_sampled(&runtime, 8, &other, 60, probed.clone(), false),
        ];
        let (rx_a, rx_b) = (
            submit_sampled(&runtime, 9, &repeats, 120, probed.clone(), false),
            submit_sampled(&runtime, 10, &other, 60, probed, false),
        );
        let together_probs = [
            rx_a.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
            rx_b.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
        ];
        for (i, (what, want, got)) in [
            ("two sequences without drafts", &plain, &plain_together.0),
            ("the other of two without drafts", &plain_other, &plain_together.1),
        ]
        .into_iter()
        .enumerate()
        {
            // How far a row's log-probability moves between the two shapes of step, over the
            // rows whose context the two probed replies share.
            let ((alone, alone_p), (together, together_p)) = (&alone_probs[i], &together_probs[i]);
            let shared = alone.iter().zip(together).take_while(|(a, b)| a == b).count();
            let moved: Vec<(usize, f32)> = (0..=shared)
                .filter_map(|p| {
                    let token = *alone.get(p)?;
                    let a = logprob_of(alone_p.get(p)?, token)?;
                    let b = logprob_of(together_p.get(p)?, token)?;
                    Some((p, (a - b).abs()))
                })
                .collect();
            let largest =
                moved.iter().copied().fold((0, 0.0f32), |m, d| if d.1 > m.1 { d } else { m });
            eprintln!(
                "RES {placement:?}: {what}: alone and together the device has the same \
                 log-probability at {} of {} rows; the largest difference {:.4} at token {}; \
                 the first rows' {:.4?} (tokens {:?})",
                moved.iter().filter(|(_, d)| *d == 0.0).count(),
                moved.len(),
                largest.1,
                largest.0,
                moved.iter().take(10).map(|(_, d)| *d).collect::<Vec<_>>(),
                &alone[..alone.len().min(10)],
            );
            let Some(at) = got.iter().zip(want.iter()).position(|(a, b)| a != b) else {
                continue;
            };
            let device_gap = |(tokens, probs): &Said| {
                let there = probs.get(at)?;
                let of = |token: u32| {
                    there.alternatives.iter().find(|a| a.token == token).map(|a| a.logprob)
                };
                Some((tokens.get(at).copied(), of(want[at]), of(got[at])))
            };
            eprintln!(
                "RES {placement:?}: {what}: the device's own log-probabilities at token {at} \
                 (written, of {} alone, of {} together): alone {:?}, together {:?}; the probed \
                 replies are the same as the first ones: alone {}, together {}",
                want[at],
                got[at],
                device_gap(&alone_probs[i]),
                device_gap(&together_probs[i]),
                alone_probs[i].0 == *want,
                together_probs[i].0 == *got,
            );
        }
        assert_nothing_missed(&model, "the answers without drafts");
        runtime.shutdown();
        drop(model);

        let (runtime, model) = start_drafting(2, placement, 16);
        warm(&model);
        let first = ask(&runtime, 1, &repeats, 120);
        // The same again: the n-gram drafter has the whole answer to offer.
        let again = ask(&runtime, 2, &repeats, 120);
        let (sampled, _) = ask_sampled(&runtime, 3, &repeats, 60, seeded.clone(), true);
        let (undrafted, _) = ask_sampled(&runtime, 4, &repeats, 120, greedy.clone(), false);
        let (rx_a, rx_b) = (submit(&runtime, 5, &repeats, 120), submit(&runtime, 6, &other, 60));
        let together = (
            rx_a.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
            rx_b.recv_timeout(Duration::from_secs(300)).unwrap().unwrap(),
        );
        assert_nothing_missed(&model, "the answers with drafts and filled tiers");
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let times = model.mtp_times();
        runtime.shutdown();
        eprintln!(
            "RES {placement:?}: {} tokens; draft rows {}, accepted {}, rejected {}; the block \
             made {} links in {} steps, verified per link {:?}, accepted {:?}; {} rows only \
             wrote keys",
            plain.len(),
            counters.draft_rows,
            counters.drafts_accepted,
            counters.drafts_rejected,
            counters.model_draft_links,
            counters.model_draft_steps,
            times.offered,
            times.accepted,
            times.key_rows,
        );
        assert!(plain.len() > 12, "{placement:?}: the answer is {} tokens", plain.len());
        assert!(counters.model_draft_links > 0, "{placement:?}: the block drafted nothing");
        assert!(counters.drafts_accepted > 0, "{placement:?}: no draft was accepted");
        assert!(counters.drafts_rejected > 0, "{placement:?}: no draft was rejected");
        // Alone, a sequence writes with drafts what it writes without, token
        // for token.
        for (what, got, want) in [
            ("drafts changed a greedy reply", &first, &plain),
            ("accepted drafts changed a greedy reply", &again, &plain),
            ("a request without drafts", &undrafted, &plain),
            ("drafts changed a sampled reply", &sampled, &plain_seeded),
        ] {
            if got != want {
                failures.push(format!("{placement:?}: {what}: {got:?} and not {want:?}"));
            }
        }
        // Next to another sequence it does up to a near tie, with drafts as
        // without: where two replies part, both tokens are near ties of the
        // reference's most likely one at that row ([`is_near_best`] at
        // [`LOGIT_ERROR`]). Both replies are the device's, but its logits are
        // not the reference's: they differ by up to 0.13 relative RMS on this
        // model (`qwen4exp_device`'s forward pass, main as the branch of #18), so
        // a pair the reference has a tenth of the spread apart can swap on the
        // device between a step of one row and a step of two. The probe above
        // prints how far apart the device has them and how far a row moves
        // between the two shapes of step (#18: at token 6, 0.20 nats apart
        // alone, the row 0.15 nats away in a step of two, where the rows before
        // it move by up to 0.005; the expert kernels give a row the same bits in
        // both, `ares-cuda`'s `a_row_gets_the_same_bits_alone_and_in_a_batch`).
        for (what, prompt, got, want) in [
            ("two sequences without drafts", &repeats, &plain_together.0, &plain),
            ("the other of two without drafts", &other, &plain_together.1, &plain_other),
            ("next to another sequence", &repeats, &together.0, &plain),
            ("the other sequence", &other, &together.1, &plain_other),
        ] {
            let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) else {
                assert_eq!(got.len(), want.len(), "{placement:?}: {what}");
                continue;
            };
            let logits = reference_logits(2, prompt, &want[..at]);
            let (a, b) = (logits[got[at] as usize], logits[want[at] as usize]);
            let largest = logits.iter().copied().fold(f32::MIN, f32::max);
            let behind = behind_the_best(&logits, got[at]).max(behind_the_best(&logits, want[at]));
            eprintln!(
                "RES {placement:?}: {what}: token {at} is {} and not {}: the reference has \
                 their logits at {a} and {b}, the largest at {largest}; {behind:.3} of the RMS \
                 behind it, a near tie is up to {:.3}",
                got[at],
                want[at],
                3.0 * LOGIT_ERROR + 1e-2,
            );
            if !is_near_best(got[at], &logits, LOGIT_ERROR)
                || !is_near_best(want[at], &logits, LOGIT_ERROR)
            {
                failures.push(format!("{placement:?}: {what}: token {at} is no near tie"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// [`start_drafting`] (with the MTP block when `draft`, else [`start`]) with page 0 alone in
/// VRAM: the K and V of every other page, the model's and the block's, lie in page-locked
/// host memory, as a mixture is served where no page pays to stay in VRAM
/// (`ares_runtime::worth::near_pages`).
fn start_far(seed: u64, placement: Placement, draft: bool) -> (Runtime, Arc<Mixture>) {
    start_far_on(open_devices(placement), seed, placement, draft)
}

/// [`start_far`] on `devices` of any backend, the ones `placement` names.
fn start_far_on<D: GpuDevice>(
    devices: Vec<D>,
    seed: u64,
    placement: Placement,
    draft: bool,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(gguf_path(seed)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let pages = 16;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, MAX_ROWS);
    opts.part.near_pages = Some(1);
    let inner =
        open_mixture(gguf, draft.then(|| draft_path(seed)).as_deref(), &devices, opts, CELLS);
    let inner = Arc::new(inner);
    let config =
        RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..RuntimeConfig::default() };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    // Room for the tier of experts and the K and V beyond VRAM next to what the
    // executor needs.
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    (runtime, inner)
}

/// The MTP block's K and V lie in host memory where the model's do (its far pool, chained
/// into the flow's with the parts' pools, 2026-12-06): with page 0 alone in VRAM, a greedy
/// reply with drafts is the reply without, token for token, in every placement. The prompt
/// spans three pages, so the block writes its far pool and reads it back in every link. The
/// made-up block's own drafts are rejected and rolled back; the same prompt asked again
/// finds its prefix in the cache and the n-gram drafter's drafts of the first answer, which
/// are accepted and which the block then follows; the next turn of the conversation finds
/// the first in the cache too. Each is the same with drafts as without.
#[test]
fn drafts_with_the_blocks_k_and_v_in_ram_change_no_token() {
    if !enabled() {
        return;
    }
    let mut failures = Vec::new();
    for placement in placements() {
        failures.extend(far_drafts_change_no_token(&format!("{placement:?}"), |draft| {
            start_far(2, placement, draft)
        }));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// [`drafts_with_the_blocks_k_and_v_in_ram_change_no_token`] on one Vulkan device
/// (`ARES_TEST_VULKAN`), whose far pool the shaders read through a table of its pieces: the
/// block's far pool too.
#[test]
fn drafts_with_the_blocks_k_and_v_in_ram_change_no_token_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let failures = far_drafts_change_no_token("Vulkan", |draft| {
        start_far_on(vec![device.clone()], 2, Placement::One, draft)
    });
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The replies of a model `start` opens (with its MTP block when asked) with page 0 alone in
/// VRAM, without drafts and with: what differs.
fn far_drafts_change_no_token<B: MixtureGpu>(
    what: &str,
    start: impl Fn(bool) -> (Runtime, Arc<Mixture<B>>),
) -> Vec<String> {
    let first = prompt(300, 7);
    let mut failures = Vec::new();
    let mut replies = Vec::new();
    for draft in [false, true] {
        let (runtime, model) = start(draft);
        warm(&model);
        let answer = ask(&runtime, 1, &first, 40);
        let again = ask(&runtime, 2, &first, 40);
        let mut next = first.clone();
        next.extend_from_slice(&answer);
        next.extend(prompt(20, 9));
        let resumed = ask(&runtime, 3, &next, 40);
        assert_nothing_missed(&model, "the answers with filled tiers");
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        runtime.shutdown();
        eprintln!(
            "FAR MTP {what}, drafts {draft}: {}, {} and {} tokens; draft rows {}, accepted {}, \
             rejected {}, the block made {} links; prefix hits {}, rows replayed {}",
            answer.len(),
            again.len(),
            resumed.len(),
            counters.draft_rows,
            counters.drafts_accepted,
            counters.drafts_rejected,
            counters.model_draft_links,
            counters.prefix_hits,
            counters.replay_rows,
        );
        assert!(answer.len() > 12, "{what}: the answer is {} tokens", answer.len());
        assert!(counters.prefix_hits >= 2, "{what}: a turn found no prefix");
        if draft {
            assert!(counters.model_draft_links > 0, "{what}: the block drafted nothing");
            assert!(counters.drafts_accepted > 0, "{what}: no draft was accepted");
            assert!(counters.drafts_rejected > 0, "{what}: no draft was rejected");
        }
        replies.push([answer, again, resumed]);
    }
    for (i, turn) in ["the first turn", "the same prompt again", "the next turn"].iter().enumerate()
    {
        let (plain, drafted) = (&replies[0][i], &replies[1][i]);
        if plain != drafted {
            failures.push(format!("{what}: {turn} with drafts is {drafted:?} and not {plain:?}"));
        }
    }
    failures
}

/// The log-probability `probs` reports for `token`: its own or an alternative's.
/// Greedy sampling that reports the 8 most likely tokens of every row with the device's own
/// log-probabilities.
fn probed() -> Sampling {
    Sampling {
        logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
        ..Sampling::default()
    }
}

fn logprob_of(probs: &TokenProbs, token: u32) -> Option<f32> {
    if probs.token == token {
        return Some(probs.logprob);
    }
    probs.alternatives.iter().find(|a| a.token == token).map(|a| a.logprob)
}

/// The CPU reference's logits of the row behind `prompt` and `written`.
fn reference_logits(seed: u64, prompt: &[u32], written: &[u32]) -> Vec<f32> {
    let gguf = Gguf::open(gguf_path(seed)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let tokens: Vec<u32> = prompt.iter().chain(written).copied().collect();
    let window = reference.window(&SequenceState::new(&c), &tokens, LogitRows::Last).unwrap();
    window.logits_of(tokens.len() - 1).unwrap().to_vec()
}

/// `<|im_start|>user\nErkläre in drei Sätzen, warum der Himmel blau
/// ist.<|im_end|>\n<|im_start|>assistant\n`, as tokens of Flash-Next, and the
/// four tokens the CPU reference and Strata continue with
/// (`tests/qwen4exp_real.rs`).
const FLASH_PROMPT: [u32; 22] = [
    248045, 846, 198, 18871, 10248, 45125, 303, 55593, 326, 179212, 11, 183857, 2607, 199908,
    242880, 5810, 13, 248046, 198, 248045, 74455, 198,
];
const FLASH_CONTINUATION: [u32; 4] = [248068, 198, 760, 1156];

/// The draft vocabulary of `ARES_TEST_DRAFT_VOCAB` (a token id per line), when
/// it is set.
fn draft_vocabulary() -> Option<Vec<u32>> {
    let path = std::env::var_os("ARES_TEST_DRAFT_VOCAB")?;
    Some(ares_model::files::read_draft_vocabulary(path.as_ref()).expect("a draft vocabulary"))
}

/// The runtime over the real model on both cards (or the one there is), with
/// every miss uploaded and none computed by the CPU, whose arithmetic is not
/// the device's: what a row computes then does not depend on where its
/// experts were found. With `draft` the model drafts with that block, in
/// windows of four rows whose price is learned from the steps that run; with
/// `dflash` with that drafter as well, in windows of eight rows; `vocabulary`
/// is the head view of a draft vocabulary for the model's drafters.
fn start_flash_with(
    path: &std::path::Path,
    draft: Option<&std::path::Path>,
    dflash: Option<Arc<ares_model::dflash::File>>,
    vocabulary: Option<&[u32]>,
) -> (Runtime, Arc<Mixture>) {
    let placement = if device_count().expect("the CUDA driver") >= 2 {
        Placement::Shared
    } else {
        Placement::One
    };
    let devices = open_devices(placement);
    start_flash_on(devices, placement, path, draft, dflash, vocabulary)
}

#[allow(clippy::too_many_arguments)]
fn start_flash_on<D: GpuDevice>(
    devices: Vec<D>,
    placement: Placement,
    path: &std::path::Path,
    draft: Option<&std::path::Path>,
    dflash: Option<Arc<ares_model::dflash::File>>,
    vocabulary: Option<&[u32]>,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, 16, MAX_ROWS, MAX_ROWS);
    opts.serve = Serve::Stream;
    opts.reserve = None;
    opts.spread = if placement == Placement::Shared { Spread::Auto } else { Spread::Layers };
    let mut inner = open_mixture(gguf, draft, &devices, opts, CELLS);
    let window = match (&dflash, draft) {
        (Some(_), _) => 8,
        (None, Some(_)) => 4,
        (None, None) => 1,
    };
    if let Some(file) = dflash {
        inner = inner.with_dflash(file).expect("the DFlash drafter fits");
    }
    if let Some(tokens) = vocabulary {
        inner = inner.with_draft_vocabulary(tokens).expect("a draft vocabulary");
    }
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: window,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    // A small tier in RAM: what has no slot in VRAM is read from the file.
    gpu.ram_limit += 1 << 30;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    (runtime, inner)
}

/// On the real model drafts change no token: Flash-Next writes with its draft
/// block, token for token, what it writes without drafts, greedy and sampled
/// with a seed, and the block's drafts are accepted. The CPU serves no miss
/// (see [`start_flash_with`]), and both replies come from one engine: two engines
/// on two cards each measure at their start how the cards share every layer
/// (the time of a read of a stream mixer on each), the share differs from
/// start to start (0.733 to 0.751 of the key heads on the faster card in eight
/// starts), and with it how the sums of a layer are cut between the cards, so
/// the comparison would be one of two arithmetics, which a near tie tells
/// apart. Needs `ARES_TEST_FLASH_NEXT` and `ARES_TEST_FLASH_NEXT_MTP`.
#[test]
fn flash_next_writes_with_drafts_what_it_writes_without() {
    if !enabled() {
        return;
    }
    let (Some(path), Some(draft)) = (
        std::env::var_os("ARES_TEST_FLASH_NEXT").map(PathBuf::from),
        std::env::var_os("ARES_TEST_FLASH_NEXT_MTP").map(PathBuf::from),
    ) else {
        eprintln!(
            "skipped: set ARES_TEST_FLASH_NEXT to the first part of Flash-Next and \
             ARES_TEST_FLASH_NEXT_MTP to the file of its MTP block"
        );
        return;
    };
    // The whole head, and with `ARES_TEST_DRAFT_VOCAB` the head view of a
    // draft vocabulary on an engine of its own.
    let vocabulary = draft_vocabulary();
    for vocabulary in
        [None, vocabulary.as_deref()].into_iter().take(1 + vocabulary.is_some() as usize)
    {
        let view = vocabulary
            .map_or("the whole head".to_owned(), |v| format!("a draft vocabulary of {}", v.len()));
        // The replies without drafts report their probabilities, which judge a reply with
        // drafts where it parts from them.
        let greedy = Sampling {
            temperature: Some(0.0),
            logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
            ..Sampling::default()
        };
        let seeded = Sampling { temperature: Some(0.8), seed: Some(5), ..Sampling::default() };
        let seeded_probs = Sampling {
            logprobs: Some(LogprobRequest { top: 8, after_chain: true }),
            ..seeded.clone()
        };
        let (runtime, model) = start_flash_with(&path, Some(&draft), None, vocabulary);
        // The replies with drafts first: a reply that repeats one the engine has
        // written is drafted by the n-gram drafter alone.
        let drafted = ask(&runtime, 1, &FLASH_PROMPT, 64);
        let (sampled, _) = ask_sampled(&runtime, 2, &FLASH_PROMPT, 48, seeded.clone(), true);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let times = model.mtp_times();
        let (plain, plain_probs) = ask_sampled(&runtime, 3, &FLASH_PROMPT, 64, greedy, false);
        let (plain_seeded, seeded_probs) =
            ask_sampled(&runtime, 4, &FLASH_PROMPT, 48, seeded_probs, false);
        let undrafted = runtime.snapshot().expect("the runtime is running").counters.draft_rows
            - counters.draft_rows;
        let stats = model.take_store_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "RES Flash-Next, {view}: {} and {} tokens; draft rows {}, accepted {}, rejected {}, {} \
         tree windows; the block made {} links in {} steps, {:.2} ms a link ({:.2} ms a step that \
         drafts); verified per link {:?}, accepted {:?}; prefix cache: {} hits, {} rows replayed",
            plain.len(),
            plain_seeded.len(),
            counters.draft_rows,
            counters.drafts_accepted,
            counters.drafts_rejected,
            counters.tree_windows,
            times.links,
            times.steps,
            times.chain_ms / times.links.max(1) as f64,
            times.chain_ms / times.steps.max(1) as f64,
            times.offered,
            times.accepted,
            counters.prefix_hits,
            counters.replay_rows,
        );
        eprintln!(
            "RES Flash-Next, {view}: the store counted {} picks, {} hits, {} misses from RAM and \
             {} from the file, {} guesses read, {} uploads",
            stats.picks,
            stats.hits,
            stats.miss_from_ram,
            stats.miss_from_disk,
            stats.guess_reads,
            stats.uploads,
        );
        assert_eq!(stats.cpu_experts, 0, "the CPU computed experts: {stats:?}");
        assert_eq!(plain[..4], FLASH_CONTINUATION, "the reference's first tokens");
        assert_eq!(undrafted, 0, "the requests without drafts were drafted for");
        assert!(times.accepted[0] > 0, "none of the block's drafts was accepted: {times:?}");
        assert!(counters.drafts_rejected > 0, "no draft was rejected");
        // A window's rows are computed in other steps than the rows of a reply without
        // drafts, so a near tie may part the replies (2026-11-23: at token 16, "," against "."
        // in the RTX 4070 and RTX 3060 split, with the whole head and the draft vocabulary
        // alike). Where they part, the reply without drafts has the token of the reply with
        // drafts close to its own (greedy), or among the tokens it could have drawn (sampled).
        for (what, got, want, probs) in [
            ("a greedy reply", &drafted, &plain, &plain_probs),
            ("a sampled reply", &sampled, &plain_seeded, &seeded_probs),
        ] {
            let Some(at) = got.iter().zip(want.iter()).position(|(a, b)| a != b) else {
                assert_eq!(got.len(), want.len(), "drafts changed the length of {what}, {view}");
                continue;
            };
            let token = got[at];
            let there = probs.get(at).expect("the reply without drafts reports every token");
            let alternative = there.alternatives.iter().find(|a| a.token == token);
            let behind = alternative.map_or(f32::INFINITY, |a| there.logprob - a.logprob);
            eprintln!(
                "RES Flash-Next, {view}: with drafts {what} parts at token {at}: {token} and not \
                 {}; without drafts their log-probabilities are {:?} and {} (the alternatives \
                 {:?})",
                want[at],
                alternative.map(|a| a.logprob),
                there.logprob,
                there.alternatives.iter().map(|a| (a.token, a.logprob)).collect::<Vec<_>>(),
            );
            match what {
                "a greedy reply" => assert!(
                    behind <= NEAR_TIE_NATS,
                    "drafts changed {what} of Flash-Next, {view}: token {at} is {token}, \
                     {behind} below the token without drafts ({got:?} against {want:?})"
                ),
                _ => assert!(
                    alternative.is_some(),
                    "drafts changed {what} of Flash-Next, {view}: token {at} is {token}, which \
                     the reply without drafts could not draw ({got:?} against {want:?})"
                ),
            }
        }
    }
}

/// How far below the most likely token a token of a reply of a real model may be in the
/// log-probabilities of the same request written without drafts, and still be a near tie that
/// the rounding of other steps flips: 0.25, the two within a factor of 1.3 of each other.
const NEAR_TIE_NATS: f32 = 0.25;

/// The same with the DFlash drafter (`ARES_TEST_DFLASH_FLASHNEXT`), which reads
/// the mean of the model's four streams: Flash-Next writes with its drafts,
/// greedy, what it writes without, on one engine, and some of them are
/// accepted.
#[test]
fn flash_next_writes_with_dflash_drafts_what_it_writes_without() {
    if !enabled() {
        return;
    }
    let (Some(path), Some(file)) = (
        std::env::var_os("ARES_TEST_FLASH_NEXT").map(PathBuf::from),
        std::env::var_os("ARES_TEST_DFLASH_FLASHNEXT").map(PathBuf::from),
    ) else {
        eprintln!(
            "skipped: set ARES_TEST_FLASH_NEXT to the first part of Flash-Next and \
             ARES_TEST_DFLASH_FLASHNEXT to its DFlash2 file"
        );
        return;
    };
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let vocabulary = draft_vocabulary();
    for vocabulary in
        [None, vocabulary.as_deref()].into_iter().take(1 + vocabulary.is_some() as usize)
    {
        let view = vocabulary
            .map_or("the whole head".to_owned(), |v| format!("a draft vocabulary of {}", v.len()));
        let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
        let (runtime, model) = start_flash_with(&path, None, Some(file.clone()), vocabulary);
        // The reply with drafts first, as above.
        let drafted = ask(&runtime, 1, &FLASH_PROMPT, 64);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let (plain, _) = ask_sampled(&runtime, 2, &FLASH_PROMPT, 64, greedy, false);
        let undrafted = runtime.snapshot().expect("the runtime is running").counters.draft_rows
            - counters.draft_rows;
        let stats = model.take_store_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "RES Flash-Next with DFlash, {view}: {} tokens in {} steps, {:.2} ms a step that only \
         drafts ({} of them); tested by position {:?}, accepted {:?}; prefix cache: {} hits, {} \
         cells cached, {} rows replayed, {} checkpoints restored",
            counters.tokens,
            counters.steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
            counters.model_draft_steps,
            &counters.drafts_tested_at[2][..7],
            &counters.drafts_accepted_at[2][..7],
            counters.prefix_hits,
            counters.cached_cells,
            counters.replay_rows,
            counters.checkpoints_restored,
        );
        assert_eq!(stats.cpu_experts, 0, "the CPU computed experts: {stats:?}");
        assert_eq!(plain[..4], FLASH_CONTINUATION, "the reference's first tokens");
        assert_eq!(undrafted, 0, "the request without drafts was drafted for");
        assert!(counters.drafts_accepted_at[2][0] > 0, "no DFlash draft was accepted");
        assert_eq!(drafted, plain, "DFlash drafts changed a greedy reply of Flash-Next, {view}");
    }
}

/// Flash-Next on the first card with its DFlash drafter on the second
/// (`Mixture::with_draft_device`) writes with its drafts, greedy, what it writes
/// without, as it does with the drafter beside the head on the same card, and its drafts
/// are accepted. The card alone holds a part of the experts, and every step uploads what it
/// misses in rounds whose sums are added in the order the experts arrive: a window's rows
/// may part from the rows alone at a near tie, judged as in
/// [`flash_next_writes_with_drafts_what_it_writes_without`] (2026-12-15: beside the head
/// the reply with drafts parted at token 38). Needs `ARES_TEST_FLASH_NEXT`,
/// `ARES_TEST_DFLASH_FLASHNEXT` and two cards.
#[test]
fn flash_next_with_its_dflash_drafter_on_the_second_card_writes_what_it_writes_without() {
    if !enabled() || device_count().expect("the CUDA driver") < 2 {
        return;
    }
    let (Some(path), Some(file)) = (
        std::env::var_os("ARES_TEST_FLASH_NEXT").map(PathBuf::from),
        std::env::var_os("ARES_TEST_DFLASH_FLASHNEXT").map(PathBuf::from),
    ) else {
        eprintln!(
            "skipped: set ARES_TEST_FLASH_NEXT to the first part of Flash-Next and \
             ARES_TEST_DFLASH_FLASHNEXT to its DFlash2 file"
        );
        return;
    };
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let mut seen = Vec::new();
    for away in [false, true] {
        let place = if away { "on the second card" } else { "beside the head" };
        let greedy = Sampling {
            temperature: Some(0.0),
            logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
            ..Sampling::default()
        };
        let (runtime, model) = start_flash_one(&path, file.clone(), away);
        let drafted = ask(&runtime, 1, &FLASH_PROMPT, 64);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let (plain, probs) = ask_sampled(&runtime, 2, &FLASH_PROMPT, 64, greedy, false);
        let report = model.away_report();
        runtime.shutdown();
        let tested: u64 = counters.drafts_tested_at[2][..7].iter().sum();
        let accepted: u64 = counters.drafts_accepted_at[2][..7].iter().sum();
        eprintln!(
            "RES Flash-Next with DFlash {place}: {} tokens in {} steps, {:.2} ms a step that only \
             drafts ({} of them); tested by position {:?}, accepted {:?}; {report:?}",
            counters.tokens,
            counters.steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
            counters.model_draft_steps,
            &counters.drafts_tested_at[2][..7],
            &counters.drafts_accepted_at[2][..7],
        );
        assert_eq!(plain[..4], FLASH_CONTINUATION, "the reference's first tokens");
        assert!(accepted > 0, "no DFlash draft was accepted ({place})");
        assert_eq!(report.is_some(), away, "the drafter's device: {report:?}");
        match drafted.iter().zip(&plain).position(|(a, b)| a != b) {
            None => assert_eq!(drafted.len(), plain.len(), "drafts changed the length ({place})"),
            Some(at) => {
                let token = drafted[at];
                let there = probs.get(at).expect("the reply without drafts reports every token");
                let alternative = there.alternatives.iter().find(|a| a.token == token);
                let behind = alternative.map_or(f32::INFINITY, |a| there.logprob - a.logprob);
                eprintln!(
                    "RES Flash-Next with DFlash {place}: the reply with drafts parts at token \
                     {at}: {token} and not {}, {behind} below it without drafts",
                    plain[at]
                );
                assert!(
                    behind <= NEAR_TIE_NATS,
                    "DFlash drafts {place} changed a greedy reply: token {at} is {token}, \
                     {behind} below the token without drafts ({drafted:?} against {plain:?})"
                );
            }
        }
        seen.push((tested, accepted));
    }
    eprintln!(
        "RES drafts tested and accepted: beside {:?}, on the second card {:?}",
        seen[0], seen[1]
    );
}

/// [`flash_next_with_its_dflash_drafter_on_the_second_card_writes_what_it_writes_without`] on two
/// Vulkan devices (`ARES_TEST_VULKAN`, two devices): Flash-Next on the first with its DFlash
/// drafter beside the head and on the second, whose taps go there over the lanes after each
/// step and whose drafts come back. A greedy reply cannot show a wrong draft (the verification
/// rejects it), so the drafts accepted with the drafter on its own device are held to those
/// accepted beside the head: a drafter that read its taps late, or into another slot, drafts for
/// another text, and few of its drafts would be taken. Needs `ARES_TEST_FLASH_NEXT` and
/// `ARES_TEST_DFLASH_FLASHNEXT`.
#[test]
fn flash_next_with_its_dflash_drafter_on_a_second_vulkan_device_writes_what_it_writes_without() {
    let Some(devices) = common::gpu::vulkan_list() else { return };
    if devices.len() < 2 {
        eprintln!("skipped: the drafter's own device is the second Vulkan device");
        return;
    }
    let (Some(path), Some(file)) = (
        std::env::var_os("ARES_TEST_FLASH_NEXT").map(PathBuf::from),
        std::env::var_os("ARES_TEST_DFLASH_FLASHNEXT").map(PathBuf::from),
    ) else {
        eprintln!(
            "skipped: set ARES_TEST_FLASH_NEXT to the first part of Flash-Next and \
             ARES_TEST_DFLASH_FLASHNEXT to its DFlash2 file"
        );
        return;
    };
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let greedy = Sampling {
        temperature: Some(0.0),
        logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
        ..Sampling::default()
    };
    let mut seen = Vec::new();
    for away in [false, true] {
        let place = if away { "on the second device" } else { "beside the head" };
        let (runtime, model) = start_flash_one_on(
            vec![devices[0].clone()],
            away.then(|| devices[1].clone()),
            &path,
            file.clone(),
        );
        let drafted = ask(&runtime, 1, &FLASH_PROMPT, 64);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let (plain, probs) = ask_sampled(&runtime, 2, &FLASH_PROMPT, 64, greedy.clone(), false);
        let report = model.away_report();
        let stats = model.take_store_stats();
        runtime.shutdown();
        let tested: u64 = counters.drafts_tested_at[2][..7].iter().sum();
        let accepted: u64 = counters.drafts_accepted_at[2][..7].iter().sum();
        eprintln!(
            "RES Flash-Next with DFlash on Vulkan {place}: {} tokens in {} steps, {:.2} ms a step \
             that only drafts ({} of them); tested by position {:?}, accepted {:?}; {report:?}",
            counters.tokens,
            counters.steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
            counters.model_draft_steps,
            &counters.drafts_tested_at[2][..7],
            &counters.drafts_accepted_at[2][..7],
        );
        if let Some(stats) = stats {
            assert_eq!(stats.cpu_experts, 0, "the CPU computed experts on Vulkan: {stats:?}");
        }
        assert_eq!(plain[..4], FLASH_CONTINUATION, "the reference's first tokens");
        assert!(accepted > 0, "no DFlash draft was accepted ({place})");
        assert_eq!(report.is_some(), away, "the drafter's device: {report:?}");
        match drafted.iter().zip(&plain).position(|(a, b)| a != b) {
            None => assert_eq!(drafted.len(), plain.len(), "drafts changed the length ({place})"),
            Some(at) => {
                let token = drafted[at];
                let there = probs.get(at).expect("the reply without drafts reports every token");
                let alternative = there.alternatives.iter().find(|a| a.token == token);
                let behind = alternative.map_or(f32::INFINITY, |a| there.logprob - a.logprob);
                eprintln!(
                    "RES Flash-Next with DFlash on Vulkan {place}: the reply with drafts parts at \
                     token {at}: {token} and not {}, {behind} below it without drafts",
                    plain[at]
                );
                assert!(
                    behind <= NEAR_TIE_NATS,
                    "DFlash drafts {place} changed a greedy reply on Vulkan: token {at} is \
                     {token}, {behind} below the token without drafts ({drafted:?} against \
                     {plain:?})"
                );
            }
        }
        seen.push((tested, accepted));
    }
    let [(_, beside), (_, there)] = [seen[0], seen[1]];
    eprintln!(
        "RES drafts tested and accepted on Vulkan: beside {:?}, on the second device {:?}",
        seen[0], seen[1]
    );
    // The run this bound was set by took the same drafts in both places (2026-12-22: 57
    // tested and 44 accepted, the same at every position). Three quarters leave room for a reply
    // that parts at a near tie, after which the windows differ; a drafter that reads its taps
    // late or into another slot drafts for another text, and few of its drafts are taken.
    assert!(
        there * 4 >= beside * 3,
        "the drafter on the second Vulkan device had {there} drafts accepted, {beside} beside the \
         head: {seen:?}"
    );
}

/// Flash-Next on the first card alone, with the DFlash drafter of `file` beside the head or,
/// with `away`, on the second card. Windows of eight rows.
fn start_flash_one(
    path: &std::path::Path,
    file: Arc<ares_model::dflash::File>,
    away: bool,
) -> (Runtime, Arc<Mixture>) {
    let other = away.then(|| Device::open(1, Wait::Spin).expect("open the second device"));
    start_flash_one_on(open_devices(Placement::One), other, path, file)
}

/// [`start_flash_one`] on `devices` of any backend, with the drafter on `other` where it is
/// given.
fn start_flash_one_on<D: GpuDevice>(
    devices: Vec<D>,
    other: Option<D>,
    path: &std::path::Path,
    file: Arc<ares_model::dflash::File>,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(Placement::One, n_layer, 16, MAX_ROWS, MAX_ROWS);
    opts.serve = Serve::Stream;
    opts.reserve = None;
    opts.spread = Spread::Layers;
    let mut inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS)
        .unwrap()
        .with_dflash(file)
        .expect("the DFlash drafter fits");
    if let Some(other) = &other {
        inner = inner.with_draft_device(other).expect("a device the model does not use");
    }
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 1 << 30;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// The runtime over the made-up model on the first card with the made-up DFlash drafter: beside
/// the head, or with `away` on the second card (`Mixture::with_draft_device`). Steps of up to
/// `rows` rows, sequences of up to `cells` cells; windows of four rows, the drafter's block.
fn start_dflash(
    path: &std::path::Path,
    file: Arc<ares_model::dflash::File>,
    away: bool,
    shape: (u32, u32),
) -> (Runtime, Arc<Mixture>) {
    start_dflash_window(path, file, away, shape, 4)
}

fn start_dflash_window(
    path: &std::path::Path,
    file: Arc<ares_model::dflash::File>,
    away: bool,
    shape: (u32, u32),
    window_rows: u32,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(Placement::One);
    let other = away.then(|| Device::open(1, Wait::Spin).expect("open the second device"));
    start_dflash_with(devices, other, path, file, shape, window_rows)
}

/// [`start_dflash_window`] on devices of any backend, with `other` a device of the drafter's
/// own when not `None`.
fn start_dflash_with<D: GpuDevice>(
    devices: Vec<D>,
    other: Option<D>,
    path: &std::path::Path,
    file: Arc<ares_model::dflash::File>,
    (rows, cells): (u32, u32),
    window_rows: u32,
) -> (Runtime, Arc<Mixture<D::Gpu>>)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(Placement::One, n_layer, 16, MAX_ROWS, rows);
    opts.part.cells = cells;
    let mut inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, cells)
        .unwrap()
        .with_dflash(file)
        .expect("the drafter fits the model");
    if let Some(other) = &other {
        inner = inner.with_draft_device(other).expect("a device the model does not use");
    }
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// What [`start_dflash_spec_with`] opens.
struct DflashStart<'a> {
    path: &'a std::path::Path,
    file: Arc<ares_model::dflash::File>,
    rows: u32,
    cells: u32,
    window_rows: u32,
    mtp: Option<&'a std::path::Path>,
    trees: bool,
}

/// Opens the made-up model on `devices` as `placement` with the DFlash drafter `file`, recording
/// the fused rows of every step on the head device. Steps of up to `rows` rows, sequences of up
/// to `cells` cells, windows of `window_rows` rows.
fn start_dflash_place_with<D: GpuDevice>(
    devices: Vec<D>,
    placement: Placement,
    path: &std::path::Path,
    file: Arc<ares_model::dflash::File>,
    (rows, cells): (u32, u32),
    window_rows: u32,
) -> (Runtime, Arc<Mixture<D::Gpu>>, DflashFused)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    start_dflash_spec_with(
        devices,
        placement,
        &DflashStart { path, file, rows, cells, window_rows, mtp: None, trees: true },
    )
}

fn start_dflash_spec_with<D: GpuDevice>(
    devices: Vec<D>,
    placement: Placement,
    spec: &DflashStart<'_>,
) -> (Runtime, Arc<Mixture<D::Gpu>>, DflashFused)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    let gguf = Gguf::open(spec.path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, 16, spec.window_rows, spec.rows);
    opts.part.cells = spec.cells;
    opts.part.logit_rows = MAX_ROWS.min(spec.rows);
    opts.part.trees = spec.trees;
    if placement == Placement::Layers {
        let parts = devices.len();
        opts.bounds = Some((0..=parts).map(|p| p * n_layer / parts).collect());
    }
    opts.part.dflash_layers =
        spec.file.config.target_layers.iter().map(|layer| *layer as usize).collect();
    let mut inner =
        Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, spec.cells).unwrap();
    if let Some(mtp) = spec.mtp {
        inner = inner.with_mtp(Gguf::open(mtp).unwrap()).expect("the MTP block fits");
    }
    let mut inner = inner.with_dflash(spec.file.clone()).expect("the drafter fits the model");
    let watch = inner.watch_dflash_fused();
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: spec.window_rows,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner, watch)
}

fn take_fused(watch: &DflashFused) -> Vec<(u32, Vec<f32>)> {
    std::mem::take(&mut *watch.lock().unwrap())
}

/// The fused rows of every step of a run, compared bit for bit with those of the one-card
/// run, step by step and value by value.
fn assert_fused_same(one: &[(u32, Vec<f32>)], two: &[(u32, Vec<f32>)], what: &str) {
    assert!(!one.is_empty(), "no steps recorded for {what}");
    assert_eq!(two.len(), one.len(), "steps of {what}");
    for (i, ((rows_one, a), (rows_two, b))) in one.iter().zip(two).enumerate() {
        assert_eq!(rows_one, rows_two, "step {i} rows of {what}");
        assert_eq!(a.len(), b.len(), "step {i} width of {what}");
        for (j, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "step {i} value {j} of the fused rows of {what}");
        }
    }
}

/// A made-up DFlash drafter whose target layers are `target_layers` and whose file names `tap`
/// when some, written under `name`.
fn dflash_file_with(
    name: &str,
    target_layers: &[u32],
    tap: Option<&str>,
) -> Arc<ares_model::dflash::File> {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4rt-{name}.gguf"));
    std::fs::write(&path, common::dflash::on_device_taps(false, target_layers, tap).build())
        .expect("the test directory is writable");
    Arc::new(ares_model::dflash::File::open(&path).expect("the made-up drafter opens"))
}

/// The synthetic model of `seed` whose indexer budget (`top_k`) is `top_k`, in a file of its
/// own.
fn gguf_path_top_k(seed: u64, top_k: usize) -> PathBuf {
    let mut synth = model(seed);
    synth.shape.top_k = top_k;
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4rt-{seed}-top-{top_k}.gguf"));
    std::fs::write(&path, synth.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)).unwrap();
    path
}

/// The model's reports have what the load of its made-up drafter measured, once: a mixture
/// measures no table of the device layout itself, so the drafter's Q8_0 is its own.
fn assert_drafter_layouts_reported<B: MixtureGpu>(model: &Mixture<B>) {
    let loads: Vec<_> = model.reports().into_iter().filter_map(|r| r.dflash).collect();
    let [load] = loads.as_slice() else { panic!("one part drives the drafter: {loads:?}") };
    eprintln!("RES the drafter's layouts: {load:?}");
    // No matrix takes the device layout on a Vulkan device without the kernels for it.
    assert_eq!(load.tables.len(), usize::from(load.matrices > 0), "{load:?}");
}

/// The made-up DFlash drafter of the made-up model: its width, layers and tokens.
fn small_dflash() -> Arc<ares_model::dflash::File> {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-dflash.gguf");
    std::fs::write(&path, common::dflash::on_device(false).build())
        .expect("the test directory is writable");
    Arc::new(ares_model::dflash::File::open(&path).expect("the made-up drafter opens"))
}

/// A DFlash drafter's best-first trees verify like chains in the mixture: on a
/// made-up model with an indexer budget wide enough for trees to be verified,
/// the drafts change no token of a greedy answer, and a tree's accepted path is
/// carried into the next step like a chain's.
fn dflash_tree_answers_unchanged(runtime: Runtime, what: &str) {
    let prompts: Vec<Vec<u32>> = (0..12).map(|i| prompt(40, 3 + i * 7)).collect();
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
    let drafted: Vec<Vec<u32>> =
        prompts.iter().zip(51..).map(|(p, id)| ask(&runtime, id, p, 18)).collect();
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    runtime.measure_drafts(None);
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .zip(71..)
        .map(|(p, id)| ask_sampled(&runtime, id, p, 18, greedy.clone(), false).0)
        .collect();
    runtime.shutdown();
    let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
    eprintln!(
        "RES DFlash tree in a mixture {what}: {} passes; tested by position {:?}, accepted {:?}",
        counters.model_draft_steps,
        &tested[..4],
        &accepted[..4],
    );
    assert_eq!(drafted, plain, "a DFlash tree changed a greedy answer ({what})");
    assert!(tested[0] >= 100, "the drafter drafted ({what}): {tested:?}");
    assert!(counters.tree_windows > 0, "no tree segment ran ({what})");
    assert!(accepted[0] > 0, "a tree's path was accepted ({what}): {tested:?} {accepted:?}");
}

#[test]
fn a_dflash_tree_in_a_mixture_verifies_like_a_chain() {
    if !enabled() {
        return;
    }
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-tree-dflash.gguf");
    let mut synth = model(43);
    synth.shape.top_k = 128;
    std::fs::write(&path, synth.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)).unwrap();
    let file = small_dflash();
    let (runtime, _) = start_dflash_window(&path, file, false, (MAX_ROWS, CELLS), 8);
    dflash_tree_answers_unchanged(runtime, "on CUDA");
}

/// [`a_dflash_tree_in_a_mixture_verifies_like_a_chain`] on one Vulkan device: the drafter's
/// best-first trees verify like chains in the made-up mixture (the drafts change no token of a
/// greedy answer), and a tree's accepted path is carried into the next step. On the default
/// made-up model the made-up drafter's drafts were not taken on Vulkan (2026-12-22: 128 tested,
/// none accepted), and the test of that model on CUDA asks for none; the tree test's model is
/// the one whose drafts are taken. The prompts are read eight rows a step, and in wide steps,
/// whose residuals the drafter reads for its context.
#[test]
fn a_dflash_tree_in_a_mixture_verifies_like_a_chain_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-tree-dflash-vulkan.gguf");
    let mut synth = model(43);
    synth.shape.top_k = 128;
    std::fs::write(&path, synth.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)).unwrap();
    for rows in [MAX_ROWS, WIDE_ROWS] {
        let devices = vec![device.clone()];
        let (runtime, _) =
            start_dflash_with(devices, None, &path, small_dflash(), (rows, CELLS), 8);
        dflash_tree_answers_unchanged(runtime, &format!("on Vulkan, steps of {rows} rows"));
    }
}

/// The same with the real Flash-Next and its DFlash drafter on one Vulkan device: Flash-Next
/// writes with its drafts, greedy, what it writes without, and some of them are accepted.
#[test]
fn flash_next_writes_with_dflash_drafts_what_it_writes_without_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let (Some(path), Some(file)) = (
        std::env::var_os("ARES_TEST_FLASH_NEXT").map(PathBuf::from),
        std::env::var_os("ARES_TEST_DFLASH_FLASHNEXT").map(PathBuf::from),
    ) else {
        eprintln!(
            "skipped: set ARES_TEST_FLASH_NEXT to the first part of Flash-Next and \
             ARES_TEST_DFLASH_FLASHNEXT to its DFlash2 file"
        );
        return;
    };
    let file = Arc::new(ares_model::dflash::File::open(&file).unwrap());
    let vocabulary = draft_vocabulary();
    for vocabulary in
        [None, vocabulary.as_deref()].into_iter().take(1 + vocabulary.is_some() as usize)
    {
        let view = vocabulary
            .map_or("the whole head".to_owned(), |v| format!("a draft vocabulary of {}", v.len()));
        let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
        let (runtime, model) = start_flash_on(
            vec![device.clone()],
            Placement::One,
            &path,
            None,
            Some(file.clone()),
            vocabulary,
        );
        let drafted = ask(&runtime, 1, &FLASH_PROMPT, 64);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        let (plain, _) = ask_sampled(&runtime, 2, &FLASH_PROMPT, 64, greedy, false);
        let stats = model.take_store_stats();
        runtime.shutdown();
        eprintln!(
            "RES Flash-Next with DFlash on Vulkan, {view}: {} tokens in {} steps; tested by \
             position {:?}, accepted {:?}",
            counters.tokens,
            counters.steps,
            &counters.drafts_tested_at[2][..7],
            &counters.drafts_accepted_at[2][..7],
        );
        if let Some(stats) = stats {
            assert_eq!(stats.cpu_experts, 0, "the CPU computed experts on Vulkan: {stats:?}");
        }
        assert_eq!(plain[..4], FLASH_CONTINUATION, "the reference's first tokens");
        assert!(counters.drafts_accepted_at[2][0] > 0, "no DFlash draft was accepted on Vulkan");
        assert_eq!(
            drafted, plain,
            "DFlash drafts changed a greedy reply of Flash-Next on Vulkan, {view}"
        );
    }
}

/// The files of a made-up model and its MTP block whose indexer budget (`top_k` 128: a dense
/// limit of 2 051 cells) covers the prompts and windows of the tree tests. With the default
/// made-up indexer (`top_k` 8, a dense limit of 11 cells) every step of a prompt of 40 tokens
/// stays chains, and no tree is ever verified.
fn tree_files(seed: u64) -> (PathBuf, PathBuf) {
    let mut synth = model(seed);
    synth.shape.top_k = 128;
    synth.shape.expert_ff = (GgmlType::Q2_0.block_values() as usize).max(64);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let (gguf, draft) = (
        dir.join(format!("q4rt-tree-{seed}.gguf")),
        dir.join(format!("q4rt-tree-{seed}-draft.gguf")),
    );
    std::fs::write(&gguf, synth.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)).unwrap();
    std::fs::write(&draft, synth.draft_bytes(Some((GgmlType::IQ2_S, GgmlType::Q2_0)))).unwrap();
    (gguf, draft)
}

/// The bytes of expert slots per device of the model of [`tree_files`] that leave some of its
/// experts without a slot in VRAM: a step of 8 rows needs at least 32 slots in a layer of 48
/// experts (a miss is uploaded into a slot), which is 4 MiB of this model's.
const TREE_SLOT_BYTES: u64 = 5 << 20;

/// A mixture's own MTP block drafts best-first trees from the sampler's candidates (no tree of
/// the test's): they change no token of a greedy answer, a tree segment runs, and its accepted
/// path is carried into the next step. `runtime` is over [`tree_files`]; shuts it down.
fn mtp_tree_answers_unchanged<B: MixtureGpu>(runtime: Runtime, model: &Mixture<B>, what: &str) {
    warm(model);
    mtp_tree_answers(runtime, model, what);
}

/// [`mtp_tree_answers_unchanged`] for a model whose tiers are filled as they are (its experts
/// may lack a slot in VRAM): what the store counted over the answers with trees.
fn mtp_tree_answers<B: MixtureGpu>(
    runtime: Runtime,
    model: &Mixture<B>,
    what: &str,
) -> ares_runtime::expert_store::StoreStats {
    let prompts: Vec<Vec<u32>> = (0..12).map(|i| prompt(40, 3 + i * 7)).collect();
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    runtime.measure_drafts(Some((DrafterKind::Mtp, 3)));
    let drafted: Vec<Vec<u32>> =
        prompts.iter().zip(51..).map(|(p, id)| ask(&runtime, id, p, 18)).collect();
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    let stats = model.take_store_stats().expect("the parts are open");
    runtime.measure_drafts(None);
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .zip(71..)
        .map(|(p, id)| ask_sampled(&runtime, id, p, 18, greedy.clone(), false).0)
        .collect();
    runtime.shutdown();
    let (tested, accepted) = (counters.drafts_tested_at[1], counters.drafts_accepted_at[1]);
    eprintln!(
        "RES MTP tree in a mixture {what}: {} passes, {} tree windows; tested by position {:?}, accepted {:?}",
        counters.model_draft_steps,
        counters.tree_windows,
        &tested[..4],
        &accepted[..4],
    );
    assert!(counters.tree_windows > 0, "no MTP tree segment ran ({what})");
    assert_eq!(drafted, plain, "an MTP tree changed a greedy answer ({what})");
    assert!(tested[0] > 0 && accepted[0] > 0, "the MTP tree drafted nothing ({what}): {tested:?}");
    stats
}

/// A mixture's draft trees verify on CUDA through its MTP block, with no tree of the test's.
#[test]
fn an_mtp_tree_in_a_mixture_verifies_like_a_chain() {
    if !enabled() {
        return;
    }
    let (gguf, draft) = tree_files(43);
    let (runtime, model) = start_window_files_on(
        open_devices(Placement::One),
        (&gguf, &draft),
        Placement::One,
        (None, false),
    );
    mtp_tree_answers_unchanged(runtime, &model, "on CUDA");
}

/// A mixture's draft trees verify on Vulkan through its MTP block (DFlash is
/// CUDA-only): the drafts change no token of a greedy answer, a tree segment
/// runs, and its accepted path is carried into the next step.
#[test]
fn an_mtp_tree_in_a_mixture_verifies_like_a_chain_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let (gguf, draft) = tree_files(44);
    let (runtime, model) =
        start_window_files_on(vec![device.clone()], (&gguf, &draft), Placement::One, (None, false));
    mtp_tree_answers_unchanged(runtime, &model, "on Vulkan");
}

/// A mixture's draft trees verify with experts that have no slot in VRAM, as a Flash-Next
/// server serves (its experts live in the tiers of VRAM, RAM and the SSD): some experts have no
/// slot, a tree's rows pick experts that only the RAM tier or the file holds, every miss is
/// uploaded (the CPU's arithmetic is not the device's), and the drafts change no token of a
/// greedy answer. The trees' read ahead (`draft_ahead`) runs with them.
#[test]
fn an_mtp_tree_in_a_mixture_verifies_like_a_chain_with_experts_beyond_vram() {
    if !enabled() {
        return;
    }
    let (gguf, draft) = tree_files(45);
    let (runtime, model) = start_window_files_sized(
        open_devices(Placement::One),
        (&gguf, &draft),
        Placement::One,
        (None, false),
        Some(TREE_SLOT_BYTES),
    );
    assert!(!fill_every_slot(&model), "every expert has a slot: the test would prove nothing");
    let (vram_slots, ram_slots, _) = model.expert_slots().expect("the parts are open");
    let stats = mtp_tree_answers(runtime, &model, "with experts beyond VRAM");
    eprintln!(
        "RES experts beyond VRAM: {vram_slots} slots in VRAM and {ram_slots} in RAM; {} picks, {} \
         hits, {} misses from RAM and {} from the file, {} guesses read, {} uploads",
        stats.picks,
        stats.hits,
        stats.miss_from_ram,
        stats.miss_from_disk,
        stats.guess_reads,
        stats.uploads,
    );
    assert!(stats.picks > stats.hits, "no expert was missed: {stats:?}");
    assert!(stats.uploads > 0, "no miss was uploaded: {stats:?}");
    assert_eq!(stats.cpu_experts, 0, "the CPU computed experts: {stats:?}");
}

/// What a test replaces in the model's draft-tree output, and what the last
/// draft-only step asked of the model's drafters.
#[derive(Default)]
struct TreeForce {
    /// The whole sequence (prompt and greedy answer): when set, every draft
    /// tree is replaced by one whose second root child and its children spell
    /// the next tokens of the sequence, ranked after a wrong root child.
    full: Option<Vec<u32>>,
    /// Per window of the last draft-only step: the newest token's position.
    next_positions: Vec<u32>,
    /// Per window of the last draft-only step: how many draft places it asked.
    links: Vec<u32>,
    /// The probabilities of every draft so far.
    probs: Vec<f32>,
}

/// A device part of the model's that overrides the draft trees of its model
/// drafter with a branched tree of the test's own, so the mixture's path commit
/// takes a branch off the best-first spine and accepts more than one draft.
struct BranchedPart {
    part: Box<dyn DeviceModel>,
    force: Arc<Mutex<TreeForce>>,
    vocab: u32,
}

impl DeviceModel for BranchedPart {
    fn logits_per_row(&self) -> u32 {
        self.part.logits_per_row()
    }
    fn enqueue(&mut self, step: &StepContext<'_>) -> Result<Option<Logits>, ModelError> {
        let result = self.part.enqueue(step);
        if result.is_ok() {
            let record = &step.record;
            let mut force = self.force.lock().unwrap();
            force.next_positions.clear();
            force.links.clear();
            if record.drafts_only() {
                for i in 0..record.segments() {
                    if record.drafter(i).is_none() {
                        continue;
                    }
                    let segment = record.segment(i);
                    force.next_positions.push(record.row(segment.row0).position);
                    force.links.push(segment.n_rows.saturating_sub(1));
                }
            }
        }
        result
    }
    fn wait(&mut self, end: &ares_cuda::Event) -> Result<(), ModelError> {
        self.part.wait(end)
    }
    fn wait_sharing(
        &mut self,
        end: &ares_cuda::Event,
        share: &std::sync::atomic::AtomicU32,
    ) -> Result<(), ModelError> {
        self.part.wait_sharing(end, share)
    }
    fn picked(&mut self, picks: &[Pick]) {
        self.part.picked(picks)
    }
    fn logit_tokens(&self) -> ares_cuda::DevicePtr {
        self.part.logit_tokens()
    }
    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.part.model_drafts()
    }
    fn transfer(
        &mut self,
        cx: &TransferContext<'_>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        self.part.transfer(cx, item)
    }
    fn tower(&mut self, stream: &ares_cuda::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        self.part.tower(stream, job)
    }
    fn graph_counts(&self) -> GraphCounts {
        self.part.graph_counts()
    }
    fn model_draft_ms(&mut self) -> f64 {
        self.part.model_draft_ms()
    }
    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        let before = out.len();
        self.part.model_draft_probs(out);
        self.force.lock().unwrap().probs.extend_from_slice(&out[before..]);
    }
    fn model_draft_tree(&mut self, out: &mut Vec<ares_runtime::DraftTreeNode>) {
        self.part.model_draft_tree(out);
        let force = self.force.lock().unwrap();
        let Some(full) = &force.full else { return };
        let mut base = 0usize;
        for (&position, &links) in force.next_positions.iter().zip(&force.links) {
            let links = links as usize;
            if links == 0 {
                continue;
            }
            if out.len() < base + links {
                out.resize(base + links, ares_runtime::DraftTreeNode::default());
            }
            for slot in &mut out[base..base + links] {
                *slot = ares_runtime::DraftTreeNode::default();
            }
            let next = position as usize + 1;
            if links >= 3 && next + 1 < full.len() {
                let true1 = full[next];
                let true2 = full[next + 1];
                let true3 = full.get(next + 2).copied();
                let mut wrong = (true1 + 1) % self.vocab;
                while wrong == true1 || wrong == true2 || Some(wrong) == true3 {
                    wrong = (wrong + 1) % self.vocab;
                }
                let node = |token, parent, depth, chance| ares_runtime::DraftTreeNode {
                    token,
                    parent,
                    depth,
                    chance,
                };
                out[base] = node(wrong, -1, 1, 0.9);
                out[base + 1] = node(true1, -1, 1, 0.8);
                out[base + 2] = node(true2, 1, 2, 0.7);
                if links >= 4
                    && let Some(true3) = true3
                {
                    out[base + 3] = node(true3, 2, 3, 0.6);
                }
            }
            base += links;
        }
    }
    fn rows_not_exact(&mut self, out: &mut Vec<u32>) {
        self.part.rows_not_exact(out)
    }
    fn sequence_faults(&mut self, out: &mut Vec<SequenceFault>) {
        self.part.sequence_faults(out)
    }
    fn paused(&self) -> bool {
        self.part.paused()
    }
    fn step_failed(&mut self, stream: &ares_cuda::Stream) {
        self.part.step_failed(stream)
    }
}

/// A mixture whose MTP block drafts with the trees replaced by one whose
/// accepted path leaves the best-first spine, at depth two and three.
#[test]
fn an_mtp_tree_in_a_mixture_accepts_a_branched_path_past_one_draft() {
    if !enabled() {
        return;
    }
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-tree-mtp-branched.gguf");
    let mut synth = model(48);
    synth.shape.top_k = 128;
    std::fs::write(&path, synth.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)).unwrap();
    let devices = open_devices(Placement::One);
    let gguf = Gguf::open(&path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(Placement::One, n_layer, 16, MAX_ROWS, MAX_ROWS);
    let inner = open_mixture(gguf, Some(&draft_path(48)), &devices, opts, CELLS);
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let force = Arc::new(Mutex::new(TreeForce::default()));
    let (shared, part, vocab) = (force.clone(), inner.clone(), inner.vocab());
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On).open(move |cx| {
        Ok(Box::new(BranchedPart { part: part.open(cx)?, force: shared.clone(), vocab }))
    }));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom += 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);

    let prompt = prompt(40, 5);
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let plain = ask_sampled(&runtime, 1, &prompt, 18, greedy, false).0;
    let mut full = prompt.clone();
    full.extend_from_slice(&plain);
    force.lock().unwrap().full = Some(full);
    runtime.measure_drafts(Some((DrafterKind::Mtp, 4)));
    let drafted = ask(&runtime, 2, &prompt, 18);
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    runtime.shutdown();
    let (tested, accepted) = (counters.drafts_tested_at[1], counters.drafts_accepted_at[1]);
    eprintln!(
        "RES branched MTP tree in a mixture: {} tree windows, {} branched; tested by position {:?}, accepted {:?}",
        counters.tree_windows,
        counters.tree_branches,
        &tested[..4],
        &accepted[..4],
    );
    assert_eq!(drafted, plain, "a branched MTP tree changed a greedy answer");
    assert!(counters.tree_windows > 0, "no MTP tree segment ran");
    assert!(counters.tree_branches > 0, "no branch off the spine was accepted");
    assert!(
        accepted[0] > 0 && accepted[1] > 0 && accepted[2] > 0,
        "the branched path accepted fewer than three drafts: {tested:?} {accepted:?}"
    );
}

/// A DFlash drafter's tree in a mixture whose accepted path leaves the
/// best-first spine past one draft: its ring gets the accepted path from the
/// step's taps and the answer is the undrafted text.
#[test]
fn a_dflash_tree_in_a_mixture_commits_a_branched_multi_row_path() {
    if !enabled() {
        return;
    }
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-tree-dflash-branch.gguf");
    let mut synth = model(43);
    synth.shape.top_k = 128;
    std::fs::write(&path, synth.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)).unwrap();
    let devices = open_devices(Placement::One);
    let gguf = Gguf::open(&path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(Placement::One, n_layer, 16, MAX_ROWS, MAX_ROWS);
    let inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS)
        .unwrap()
        .with_dflash(small_dflash())
        .expect("the drafter fits the model");
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let force = Arc::new(Mutex::new(TreeForce::default()));
    let (shared, part, vocab) = (force.clone(), inner.clone(), inner.vocab());
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On).open(move |cx| {
        Ok(Box::new(BranchedPart { part: part.open(cx)?, force: shared.clone(), vocab }))
    }));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom += 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");

    // Its plain answer has no near tie: the two most probable tokens lie 0.15
    // nats apart or more at each of its 18 tokens, and the
    // logits of a mixture's prompt move by about 0.01 from run to run (#457).
    let prompt = prompt(40, 49);
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let plain = ask_sampled(&runtime, 1, &prompt, 18, greedy, false).0;
    let mut full = prompt.clone();
    full.extend_from_slice(&plain);
    force.lock().unwrap().full = Some(full);
    runtime.measure_drafts(Some((DrafterKind::Dflash, 4)));
    let drafted = ask(&runtime, 2, &prompt, 18);
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    runtime.shutdown();
    let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
    eprintln!(
        "RES branched DFlash tree in a mixture: {} tree windows, {} branched; tested by position \
         {:?}, accepted {:?}",
        counters.tree_windows,
        counters.tree_branches,
        &tested[..4],
        &accepted[..4],
    );
    assert_eq!(drafted, plain, "a branched DFlash tree changed a greedy answer");
    assert!(counters.tree_windows > 0, "no DFlash tree segment ran");
    assert!(counters.tree_branches > 0, "no branch off the spine was accepted");
    assert!(
        accepted[0] > 0 && accepted[1] > 0,
        "the branched path accepted fewer than two drafts: {tested:?} {accepted:?}"
    );
}

/// The tap a drafter's file names reaches the device of a model the runtime runs
/// ([`Mixture::with_dflash`]): with `attn_input` the same drafter has other chances for its
/// drafts than with `layer_input`, which is what this model gives a file without the key.
#[test]
fn a_mixture_gives_its_dflash_drafter_the_tap_its_file_names() {
    if !enabled() {
        return;
    }
    let path = gguf_path(43);
    let drafter = |tap: Option<&str>| {
        let name = format!("q4rt-dflash-tap-{}.gguf", tap.unwrap_or("none"));
        let file = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let mut made = common::dflash::on_device(false);
        if let Some(tap) = tap {
            made = made.str("dflash.target_feature_tap", tap);
        }
        std::fs::write(&file, made.build()).unwrap();
        Arc::new(ares_model::dflash::File::open(&file).unwrap())
    };
    let chances = |tap: Option<&str>| -> Vec<f32> {
        let devices = open_devices(Placement::One);
        let gguf = Gguf::open(&path).unwrap();
        let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
        let opts = options(Placement::One, n_layer, 16, MAX_ROWS, MAX_ROWS);
        let inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS)
            .unwrap()
            .with_dflash(drafter(tap))
            .expect("the drafter fits the model");
        let inner = Arc::new(inner);
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            window_rows: 4,
            warm_up: false,
            ..RuntimeConfig::default()
        };
        let force = Arc::new(Mutex::new(TreeForce::default()));
        let (shared, part, vocab) = (force.clone(), inner.clone(), inner.vocab());
        let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On).open(move |cx| {
            Ok(Box::new(BranchedPart { part: part.open(cx)?, force: shared.clone(), vocab }))
        }));
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom += 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
        ask(&runtime, 1, &prompt(40, 5), 8);
        runtime.shutdown();
        let mut force = force.lock().unwrap();
        std::mem::take(&mut force.probs)
    };
    let [plain, residual, mixed] = [None, Some("layer_input"), Some("attn_input")].map(chances);
    eprintln!("RES first drafts: {:?} {:?} {:?}", &plain[..3], &residual[..3], &mixed[..3]);
    // The first pass stands on the prompt alone, whose text is the same.
    let far = |a: &[f32], b: &[f32]| a.iter().zip(b).take(3).any(|(a, b)| (a - b).abs() > 1e-2);
    assert!(!far(&plain, &residual), "a file without the key reads the residual here");
    assert!(far(&mixed, &residual), "the drafter reads the residual whatever its file names");
}

/// A DFlash drafter on a device of its own: the model on the first card, the drafter with its
/// ring and a copy of the draft head on the second, whose rows of the taps go there after each
/// step and whose drafts come back. Every window carries three of its drafts, one sequence at a
/// time and two at once (a pass of two windows), and after a prompt of 1100 tokens read in one
/// step, whose taps go in two pieces (1024 rows a piece). The text is the text without drafts
/// (after the long prompt, up to a near tie), and one sequence at a time the drafter drafts
/// what it drafts beside the head: the same drafts tested and accepted by position (the
/// drafter's arithmetic is the same on both cards). Two sequences at once are not compared by
/// their drafts: how many windows they have depends on whether both join a step, which is
/// timing (2026-12-16: 144 or 146 tested at the first position, on either card).
#[test]
fn a_dflash_drafter_on_a_device_of_its_own_drafts_what_it_drafts_beside_the_head() {
    if !enabled() {
        return;
    }
    if device_count().expect("the CUDA driver") < 2 {
        eprintln!("skipped: the drafter's own device is the second card");
        return;
    }
    // The route the drafter's rows and drafts take: peer copies, or page-locked host memory
    // where the driver gives no peer access (a stock driver for these two cards).
    let cards = [0, 1].map(|ordinal| Device::open(ordinal, Wait::Block).unwrap());
    eprintln!("RES route between the cards: {:?}", ares_cuda::Route::pair(&cards[0], &cards[1]));
    drop(cards);
    let path = gguf_path(41);
    let file = small_dflash();
    let prompts = [prompt(40, 3), prompt(29, 8)];
    let long = prompt(1100, 5);
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let mut runs = Vec::new();
    for away in [false, true] {
        let (runtime, model) = start_dflash(&path, file.clone(), away, (MAX_ROWS, CELLS));
        runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
        // One sequence at a time, then both at once.
        let alone: Vec<Vec<u32>> =
            prompts.iter().zip(1..).map(|(p, id)| ask(&runtime, id, p, 40)).collect();
        let lone = runtime.snapshot().expect("the runtime is running").counters;
        let together: Vec<Vec<u32>> = prompts
            .iter()
            .zip(11..)
            .map(|(p, id)| submit(&runtime, id, p, 40))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|rx| rx.recv_timeout(Duration::from_secs(300)).expect("an answer").unwrap())
            .collect();
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        runtime.measure_drafts(None);
        let plain: Vec<Vec<u32>> = prompts
            .iter()
            .zip(21..)
            .map(|(p, id)| ask_sampled(&runtime, id, p, 40, greedy.clone(), false).0)
            .collect();
        assert_drafter_layouts_reported(&model);
        let report = model.away_report();
        runtime.shutdown();
        let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
        eprintln!(
            "RES DFlash {}: {} passes, {:.3} ms a pass; tested by position {:?}, accepted {:?}; \
             {report:?}",
            if away { "on its own device" } else { "beside the head" },
            counters.model_draft_steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
            &tested[..4],
            &accepted[..4],
        );
        assert_eq!(alone, plain, "the drafts changed the text, one sequence at a time");
        assert_eq!(together, plain, "the drafts changed the text, two sequences at once");
        assert!(tested[0] >= 20, "the drafter drafted: {tested:?}");
        assert_eq!(report.is_some(), away, "the drafter's device: {report:?}");
        if let Some(report) = report {
            assert!(report.taken > 0 && report.taken <= report.room, "{report:?}");
        }

        // A prompt of more than a piece, in one step of up to 2048 rows. After it the made-up
        // model's logits are flat, and its text differs from run to run at near ties
        // (2026-12-16: by 0.02 to 0.06 nats, beside the head too), so the drafts it has are not
        // compared between the two devices: this checks that the pieces go, and the text.
        let (runtime, _) = start_dflash(&path, file.clone(), away, (2048, 2048));
        runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
        let drafted = ask(&runtime, 31, &long, 24);
        let wide = runtime.snapshot().expect("the runtime is running").counters;
        runtime.measure_drafts(None);
        let judged = Sampling {
            logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
            ..greedy.clone()
        };
        let (undrafted, probs) = ask_sampled(&runtime, 32, &long, 24, judged, false);
        runtime.shutdown();
        eprintln!(
            "RES DFlash {} after {} tokens of prompt: {} steps, {} passes; tested by position \
             {:?}, accepted {:?}",
            if away { "on its own device" } else { "beside the head" },
            long.len(),
            wide.steps,
            wide.model_draft_steps,
            &wide.drafts_tested_at[2][..4],
            &wide.drafts_accepted_at[2][..4],
        );
        // A window's rows may part from the rows alone at such a near tie, judged as
        // Flash-Next's are.
        if let Some(at) = drafted.iter().zip(&undrafted).position(|(a, b)| a != b) {
            let there = probs.get(at).expect("the reply without drafts reports every token");
            let alternative = there.alternatives.iter().find(|a| a.token == drafted[at]);
            let behind = alternative.map_or(f32::INFINITY, |a| there.logprob - a.logprob);
            eprintln!(
                "RES the reply with drafts after the long prompt parts at token {at}, {behind} \
                 below the token without drafts"
            );
            assert!(
                behind <= NEAR_TIE_NATS,
                "the drafts changed the text after a long prompt at token {at}: {drafted:?} \
                 against {undrafted:?}"
            );
        }
        assert!(wide.drafts_tested_at[2][0] >= 10, "the drafter drafted: {wide:?}");
        assert!(wide.steps <= 24, "the prompt was read in one step: {} steps", wide.steps);
        runs.push((lone.drafts_tested_at[2], lone.drafts_accepted_at[2]));
    }
    assert_eq!(runs[0], runs[1], "the drafter on its own device drafted otherwise");
}

/// [`a_dflash_drafter_on_a_device_of_its_own_drafts_what_it_drafts_beside_the_head`] on two
/// Vulkan devices (`ARES_TEST_VULKAN`, two devices): the 4070 and the 3060 hold the model and,
/// when `away`, the model holds the 4070 and the drafter with its ring and a copy of the draft
/// head the 3060. Every window carries three of its drafts, one sequence at a time and two at
/// once, and after a prompt of 1100 tokens, read 8 rows a step (a mixture's most on Vulkan).
/// The text is the text without drafts, token for token (after the long prompt, up to a near
/// tie, as on CUDA), and one sequence at a time the drafter drafts on its own device what it
/// drafts beside the head.
///
/// Every expert has a VRAM slot before the first request ([`warm`]): Vulkan reads no expert
/// where it lies in RAM, so a miss of a cold store is uploaded or computed on the CPU, whichever
/// the measured costs say at that moment, and the CPU's arithmetic is not the device's. With a
/// cold store the first text parted now and then at a near tie (2026-12-22: 3 runs in 59, at
/// token 16 of the first prompt, 0.249 nats below the token without drafts, beside the head as
/// well as away).
#[test]
fn a_dflash_drafter_on_a_vulkan_device_of_its_own_drafts_what_it_drafts_beside_the_head() {
    let Some(devices) = common::gpu::vulkan_list() else { return };
    if devices.len() < 2 {
        eprintln!("skipped: the drafter's own device is the second Vulkan device");
        return;
    }
    let path = gguf_path(41);
    let file = small_dflash();
    let prompts = [prompt(40, 3), prompt(29, 8)];
    let long = prompt(1100, 5);
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    let judged = Sampling {
        logprobs: Some(LogprobRequest { top: 8, after_chain: false }),
        ..greedy.clone()
    };
    let mut runs = Vec::new();
    for away in [false, true] {
        let place = if away { "on its own device" } else { "beside the head" };
        let (runtime, model) = start_dflash_with(
            vec![devices[0].clone()],
            away.then(|| devices[1].clone()),
            &path,
            file.clone(),
            (MAX_ROWS, CELLS),
            4,
        );
        warm(&model);
        runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
        let alone: Vec<Vec<u32>> =
            prompts.iter().zip(1..).map(|(p, id)| ask(&runtime, id, p, 40)).collect();
        let lone = runtime.snapshot().expect("the runtime is running").counters;
        let together: Vec<Vec<u32>> = prompts
            .iter()
            .zip(11..)
            .map(|(p, id)| submit(&runtime, id, p, 40))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|rx| rx.recv_timeout(Duration::from_secs(300)).expect("an answer").unwrap())
            .collect();
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        runtime.measure_drafts(None);
        let plain: Vec<Said> = prompts
            .iter()
            .zip(21..)
            .map(|(p, id)| ask_sampled(&runtime, id, p, 40, judged.clone(), false))
            .collect();
        assert_nothing_missed(&model, &format!("the texts with filled tiers, {place}"));
        assert_drafter_layouts_reported(&model);
        let report = model.away_report();
        runtime.shutdown();
        let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
        eprintln!(
            "RES DFlash on Vulkan {place}: {} passes, {:.3} ms a pass; tested by position {:?}, \
             accepted {:?}; {report:?}",
            counters.model_draft_steps,
            counters.model_draft_us as f64 / 1e3 / counters.model_draft_steps.max(1) as f64,
            &tested[..4],
            &accepted[..4],
        );
        for (what, texts) in
            [("one sequence at a time", &alone), ("two sequences at once", &together)]
        {
            for (got, (want, probs)) in texts.iter().zip(&plain) {
                if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
                    let there =
                        probs.get(at).expect("the reply without drafts reports every token");
                    let alternative = there.alternatives.iter().find(|a| a.token == got[at]);
                    let behind = alternative.map_or(f32::INFINITY, |a| there.logprob - a.logprob);
                    panic!(
                        "the drafts changed the text {place}, {what}, at token {at}, {behind} \
                         below the token without drafts: {got:?} against {want:?}"
                    );
                }
                assert_eq!(got.len(), want.len(), "the drafts changed the length, {what}");
            }
        }
        assert!(tested[0] >= 20, "the drafter drafted: {tested:?}");
        assert_eq!(report.is_some(), away, "the drafter's device: {report:?}");
        if let Some(report) = report {
            assert!(report.taken > 0 && report.taken <= report.room, "{report:?}");
        }
        let (runtime, model) = start_dflash_with(
            vec![devices[0].clone()],
            away.then(|| devices[1].clone()),
            &path,
            file.clone(),
            (MAX_ROWS, 2048),
            4,
        );
        warm(&model);
        runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
        let drafted = ask(&runtime, 31, &long, 24);
        let wide = runtime.snapshot().expect("the runtime is running").counters;
        runtime.measure_drafts(None);
        let (undrafted, probs) = ask_sampled(&runtime, 32, &long, 24, judged.clone(), false);
        runtime.shutdown();
        eprintln!(
            "RES DFlash on Vulkan {place} after {} tokens of prompt: {} steps, {} passes; tested \
             by position {:?}, accepted {:?}",
            long.len(),
            wide.steps,
            wide.model_draft_steps,
            &wide.drafts_tested_at[2][..4],
            &wide.drafts_accepted_at[2][..4],
        );
        // After the long prompt the made-up model's logits are flat: a window's rows may part
        // from the rows alone at a near tie, judged as Flash-Next's are (as on CUDA).
        if let Some(at) = drafted.iter().zip(&undrafted).position(|(a, b)| a != b) {
            let there = probs.get(at).expect("the reply without drafts reports every token");
            let alternative = there.alternatives.iter().find(|a| a.token == drafted[at]);
            let behind = alternative.map_or(f32::INFINITY, |a| there.logprob - a.logprob);
            eprintln!(
                "RES DFlash on Vulkan {place}: the reply after the long prompt parts at token \
                 {at}, {behind} below the token without drafts"
            );
            assert!(
                behind <= NEAR_TIE_NATS,
                "the drafts changed the text after a long prompt at token {at}: {drafted:?} \
                 against {undrafted:?}"
            );
        }
        assert!(wide.drafts_tested_at[2][0] >= 10, "the drafter drafted: {wide:?}");
        let pieces = long.len().div_ceil(MAX_ROWS as usize) as u64;
        assert!(
            wide.steps <= pieces + 24,
            "the prompt was read {MAX_ROWS} rows a step: {} steps",
            wide.steps
        );
        runs.push((lone.drafts_tested_at[2], lone.drafts_accepted_at[2]));
    }
    assert_eq!(runs[0], runs[1], "the drafter on its own Vulkan device drafted otherwise");
}

/// A mixture split by layers over two devices, with a DFlash drafter on the last one: the text
/// with its drafts is the text without, the fused rows on the last device equal the one-card
/// run's step by step, and the taps lie all on the first device and on both devices, for both
/// tap forms.
#[test]
fn a_mixture_dflash_reads_taps_of_layers_split_over_two_cuda_devices() {
    if !enabled() {
        return;
    }
    layer_split_dflash_on::<Device>("CUDA");
}

/// [`a_mixture_dflash_reads_taps_of_layers_split_over_two_cuda_devices`] on Vulkan.
#[test]
fn a_mixture_dflash_reads_taps_of_layers_split_over_two_vulkan_devices() {
    if !common::gpu::vulkan_enabled() {
        return;
    }
    layer_split_dflash_on::<ares_vulkan::Device>("Vulkan");
}

fn layer_split_dflash_on<D: common::gpu::TestDevice>(backend: &str)
where
    D::Gpu: MixtureGpu + ares_runtime::Backend,
{
    if D::count() < 2 {
        eprintln!("skipped: a layer split needs two {backend} devices");
        return;
    }
    let path = gguf_path_top_k(43, 128);
    let prompts = [prompt(40, 3), prompt(29, 8)];
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    for tap in [None, Some("attn_input")] {
        for (layers_where, layers) in
            [("on the first device", &[1u32, 3][..]), ("on both devices", &[1, 5][..])]
        {
            let name = format!(
                "layers-{}-{}",
                tap.unwrap_or("layer_input"),
                layers.iter().map(u32::to_string).collect::<Vec<_>>().join("-")
            );
            let file = dflash_file_with(&name, layers, tap);
            let one = || {
                let (runtime, model, watch) = start_dflash_place_with(
                    vec![D::open(0)],
                    Placement::One,
                    &path,
                    file.clone(),
                    (MAX_ROWS, CELLS),
                    8,
                );
                warm(&model);
                (runtime, model, watch)
            };
            let two = || {
                let (runtime, model, watch) = start_dflash_place_with(
                    vec![D::open(0), D::open(1)],
                    Placement::Layers,
                    &path,
                    file.clone(),
                    (MAX_ROWS, CELLS),
                    8,
                );
                warm(&model);
                (runtime, model, watch)
            };
            // The fused state of every step, with no drafter taking part: one device against a
            // layer split, the same prompt and the same steps.
            let (runtime, _model, watch) = one();
            runtime.measure_drafts(None);
            let plain_one = ask_sampled(&runtime, 1, &prompts[0], 12, greedy.clone(), false).0;
            let fused_one = std::mem::take(&mut *watch.lock().unwrap());
            runtime.shutdown();
            let (runtime, _model, watch) = two();
            runtime.measure_drafts(None);
            let plain_two = ask_sampled(&runtime, 1, &prompts[0], 12, greedy.clone(), false).0;
            let fused_two = std::mem::take(&mut *watch.lock().unwrap());
            runtime.shutdown();
            assert_eq!(
                plain_two, plain_one,
                "the text of a layer split, {backend}, {layers_where}"
            );
            assert_fused_same(
                &fused_one,
                &fused_two,
                &format!("{backend}, {layers_where}, tap case {tap:?}"),
            );
            // With its drafts: the text is the text without, and drafts are accepted.
            let (runtime, _model, _watch) = two();
            runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
            let drafted: Vec<Vec<u32>> = prompts
                .iter()
                .enumerate()
                .map(|(i, prompt)| ask(&runtime, 10 + i as u64, prompt, 24))
                .collect();
            let counters = runtime.snapshot().expect("the runtime is running").counters;
            runtime.measure_drafts(None);
            let plain: Vec<Vec<u32>> = prompts
                .iter()
                .enumerate()
                .map(|(i, prompt)| {
                    ask_sampled(&runtime, 20 + i as u64, prompt, 24, greedy.clone(), false).0
                })
                .collect();
            runtime.shutdown();
            let (tested, accepted) = (counters.drafts_tested_at[2], counters.drafts_accepted_at[2]);
            eprintln!(
                "RES {backend}, DFlash taps {layers_where}, {tap:?}: {} tested, {} accepted; \
                 {} steps match one device",
                tested[..7].iter().sum::<u64>(),
                accepted[..7].iter().sum::<u64>(),
                fused_one.len(),
            );
            assert_eq!(drafted, plain, "drafts changed the text, {backend}, {layers_where}");
            assert!(tested[0] >= 20, "the drafter drafted: {tested:?}");
        }
    }
    // A prefix hit, two sequences at once and a cancellation in a draft window, with the taps
    // on both devices.
    let file = dflash_file_with(&format!("layers-scenarios-{backend}"), &[1, 5], None);
    let (runtime, model, _watch) = start_dflash_place_with(
        vec![D::open(0), D::open(1)],
        Placement::Layers,
        &path,
        file.clone(),
        (MAX_ROWS, CELLS),
        8,
    );
    warm(&model);
    runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
    let first = ask(&runtime, 30, &prompts[0], 16);
    let before = runtime.snapshot().expect("the runtime is running").counters;
    let again = ask(&runtime, 31, &prompts[0], 16);
    let after = runtime.snapshot().expect("the runtime is running").counters;
    assert_eq!(again, first, "a prefix hit changed the text, {backend}");
    assert!(after.prefix_hits > before.prefix_hits, "no prefix hit, {backend}: {after:?}");
    assert!(after.replay_rows > before.replay_rows, "no replayed rows, {backend}: {after:?}");
    let (rx_a, rx_b) =
        (submit(&runtime, 32, &prompts[0], 20), submit(&runtime, 33, &prompts[1], 20));
    let together = [
        rx_a.recv_timeout(Duration::from_secs(300)).expect("an answer").unwrap(),
        rx_b.recv_timeout(Duration::from_secs(300)).expect("an answer").unwrap(),
    ];
    runtime.measure_drafts(None);
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .enumerate()
        .map(|(i, prompt)| {
            ask_sampled(&runtime, 40 + i as u64, prompt, 20, greedy.clone(), false).0
        })
        .collect();
    assert_eq!(together[0], plain[0], "two sequences at once changed the first answer, {backend}");
    assert_eq!(together[1], plain[1], "two sequences at once changed the second answer, {backend}");
    runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
    let want = ask(&runtime, 50, &prompts[1], 16);
    let (tx, rx) = mpsc::channel();
    let sink = EventSink::new(move |event| {
        if let Event::Done { finish, .. } = event {
            let _ = tx.send(finish);
        }
        true
    });
    let words: Vec<String> = prompts[0].iter().map(|t| format!("t{t}")).collect();
    runtime
        .submit(
            GenerateRequest {
                lora: None,
                model: "made".into(),
                prompt: Prompt::Text(words.join(" ")),
                sampling: Sampling::default(),
                max_tokens: Some(400),
                stop: Vec::new(),
                draft: true,
                cache: true,
                structure: None,
                priority: 0,
                id: RequestId(51),
            },
            sink,
        )
        .unwrap();
    std::thread::sleep(Duration::from_millis(200));
    runtime.cancel(RequestId(51));
    let finish = rx.recv_timeout(Duration::from_secs(60)).expect("the cancelled request ends");
    assert_eq!(format!("{finish:?}"), "Cancelled", "{backend}");
    assert_eq!(ask(&runtime, 52, &prompts[1], 16), want, "after a cancel, {backend}");
    runtime.shutdown();

    // A step of 4 rows in a step of up to 5 rows with two taps of the first device: a parcel
    // of 5 rows ends inside the second tap.
    {
        let file = dflash_file_with(&format!("layers-pack-{backend}"), &[1, 3], None);
        let pack_prompt = prompt(9, 3);
        let mut runs = Vec::new();
        for (name, devices, placement) in [
            ("one card", vec![D::open(0)], Placement::One),
            ("layer split", vec![D::open(0), D::open(1)], Placement::Layers),
        ] {
            let (runtime, model, watch) =
                start_dflash_place_with(devices, placement, &path, file.clone(), (5, CELLS), 5);
            warm(&model);
            runtime.measure_drafts(None);
            let text = ask_sampled(&runtime, 1, &pack_prompt, 6, greedy.clone(), false).0;
            let fused = take_fused(&watch);
            runtime.shutdown();
            runs.push((name, text, fused));
        }
        assert_eq!(runs[0].1, runs[1].1, "the text of a 5-row step, {backend}");
        assert!(
            runs[1].2.iter().any(|(rows, _)| *rows == 4),
            "no 4-row step in {backend}: {:?}",
            runs[1].2.iter().map(|(rows, _)| *rows).collect::<Vec<_>>()
        );
        assert_fused_same(&runs[0].2, &runs[1].2, &format!("{backend}, 5-row step"));
    }

    // Decode windows with drafts, chains only and trees, and the steps after a cancelled
    // window.
    let tree_prompts: Vec<Vec<u32>> = (0..12).map(|i| prompt(40, 3 + i * 7)).collect();
    {
        let file = dflash_file_with(&format!("layers-chain-{backend}"), &[1, 5], None);
        let mut runs = Vec::new();
        for (name, devices, placement) in [
            ("one card", vec![D::open(0)], Placement::One),
            ("layer split", vec![D::open(0), D::open(1)], Placement::Layers),
        ] {
            let (runtime, model, watch) = start_dflash_spec_with(
                devices,
                placement,
                &DflashStart {
                    path: &path,
                    file: file.clone(),
                    rows: MAX_ROWS,
                    cells: CELLS,
                    window_rows: 8,
                    mtp: None,
                    trees: false,
                },
            );
            warm(&model);
            runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
            let texts: Vec<Vec<u32>> = tree_prompts
                .iter()
                .enumerate()
                .map(|(i, prompt)| ask(&runtime, 100 + i as u64, prompt, 18))
                .collect();
            let counters = runtime.snapshot().expect("the runtime is running").counters;
            let fused = take_fused(&watch);
            runtime.shutdown();
            runs.push((name, texts, counters, fused));
        }
        assert_eq!(runs[0].1, runs[1].1, "drafted window text, {backend}");
        assert_eq!(runs[1].2.tree_windows, 0, "trees ran in {backend}");
        assert!(runs[1].2.draft_rows > 0, "no draft rows in {backend}: {:?}", runs[1].2);
        assert!(
            runs[1].2.drafts_tested_at[2][0] >= 20,
            "the chain drafter did not draft in {backend}: {:?}",
            runs[1].2
        );
        assert!(
            runs[1].2.drafts_accepted_at[2][0] > 0,
            "no chain draft accepted in {backend}: {:?}",
            runs[1].2
        );
        assert_fused_same(
            &runs[0].3,
            &runs[1].3,
            &format!("{backend}, decode windows with drafts"),
        );
    }
    {
        let file = dflash_file_with(&format!("layers-tree-{backend}"), &[1, 5], None);
        let mut runs = Vec::new();
        for (name, devices, placement) in [
            ("one card", vec![D::open(0)], Placement::One),
            ("layer split", vec![D::open(0), D::open(1)], Placement::Layers),
        ] {
            let (runtime, model, watch) = start_dflash_place_with(
                devices,
                placement,
                &path,
                file.clone(),
                (MAX_ROWS, CELLS),
                8,
            );
            warm(&model);
            runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
            let texts: Vec<Vec<u32>> = tree_prompts
                .iter()
                .enumerate()
                .map(|(i, prompt)| ask(&runtime, 200 + i as u64, prompt, 18))
                .collect();
            let counters = runtime.snapshot().expect("the runtime is running").counters;
            let fused = take_fused(&watch);
            runtime.shutdown();
            runs.push((name, texts, counters, fused));
        }
        assert_eq!(runs[0].1, runs[1].1, "draft tree text, {backend}");
        assert!(runs[1].2.tree_windows > 0, "no tree windows in {backend}: {:?}", runs[1].2);
        assert!(
            runs[1].2.drafts_accepted_at[2][0] > 0,
            "no tree draft accepted in {backend}: {:?}",
            runs[1].2
        );
        assert_fused_same(&runs[0].3, &runs[1].3, &format!("{backend}, draft tree"));
    }
    {
        let file = dflash_file_with(&format!("layers-cancel-{backend}"), &[1, 5], None);
        let cancel_run =
            |devices: Vec<D>, placement: Placement| -> (Vec<u32>, Vec<(u32, Vec<f32>)>) {
                let (runtime, model, watch) = start_dflash_place_with(
                    devices,
                    placement,
                    &path,
                    file.clone(),
                    (MAX_ROWS, CELLS),
                    8,
                );
                warm(&model);
                runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
                let before = runtime.snapshot().expect("the runtime is running").counters;
                let (tx, rx) = mpsc::channel();
                let sink = EventSink::new(move |event| {
                    if let Event::Done { finish, .. } = event {
                        let _ = tx.send(finish);
                    }
                    true
                });
                let words: Vec<String> = prompts[0].iter().map(|t| format!("t{t}")).collect();
                runtime
                    .submit(
                        GenerateRequest {
                            lora: None,
                            model: "made".into(),
                            prompt: Prompt::Text(words.join(" ")),
                            sampling: greedy.clone(),
                            max_tokens: Some(2000),
                            stop: Vec::new(),
                            draft: true,
                            cache: true,
                            structure: None,
                            priority: 0,
                            id: RequestId(51),
                        },
                        sink,
                    )
                    .unwrap();
                std::thread::sleep(Duration::from_millis(200));
                runtime.cancel(RequestId(51));
                let finish =
                    rx.recv_timeout(Duration::from_secs(60)).expect("the cancelled request ends");
                assert_eq!(format!("{finish:?}"), "Cancelled", "{backend}");
                let after = runtime.snapshot().expect("the runtime is running").counters;
                assert!(
                    after.draft_rows > before.draft_rows,
                    "the cancelled request ran no draft window in {backend}: {:?} against {:?}",
                    before,
                    after
                );
                let _ = take_fused(&watch);
                let text = ask_sampled(&runtime, 52, &prompts[1], 12, greedy.clone(), true).0;
                let fused = take_fused(&watch);
                runtime.shutdown();
                (text, fused)
            };
        let one = cancel_run(vec![D::open(0)], Placement::One);
        let two = cancel_run(vec![D::open(0), D::open(1)], Placement::Layers);
        assert_eq!(one.0, two.0, "the text after a cancelled window, {backend}");
        assert_fused_same(&one.1, &two.1, &format!("{backend}, steps after a cancelled window"));
    }
    {
        let file = dflash_file_with(&format!("layers-both-{backend}"), &[1, 5], None);
        let (model_path, mtp_path) = tree_files(43);
        let mut runs = Vec::new();
        for (name, devices, placement) in [
            ("one card", vec![D::open(0)], Placement::One),
            ("layer split", vec![D::open(0), D::open(1)], Placement::Layers),
        ] {
            let (runtime, model, watch) = start_dflash_spec_with(
                devices,
                placement,
                &DflashStart {
                    path: &model_path,
                    file: file.clone(),
                    rows: MAX_ROWS,
                    cells: CELLS,
                    window_rows: 8,
                    mtp: Some(&mtp_path),
                    trees: true,
                },
            );
            warm(&model);
            assert!(model.mtp_report().is_some(), "the MTP block did not open in {backend}");
            runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
            let mut texts: Vec<Vec<u32>> = tree_prompts
                .iter()
                .enumerate()
                .map(|(i, prompt)| ask(&runtime, 300 + i as u64, prompt, 18))
                .collect();
            runtime.measure_drafts(Some((DrafterKind::Mtp, 3)));
            texts.extend(
                tree_prompts
                    .iter()
                    .enumerate()
                    .map(|(i, prompt)| ask(&runtime, 320 + i as u64, prompt, 18)),
            );
            let counters = runtime.snapshot().expect("the runtime is running").counters;
            let fused = take_fused(&watch);
            runtime.shutdown();
            runs.push((name, texts, counters, fused));
        }
        assert_eq!(runs[0].1, runs[1].1, "the text with DFlash and MTP together, {backend}");
        assert!(
            runs[1].2.drafts_accepted_at[2][0] > 0,
            "no DFlash draft accepted beside the MTP block in {backend}: {:?}",
            runs[1].2
        );
        assert!(
            runs[1].2.drafts_tested_at[1][0] > 0 && runs[1].2.drafts_accepted_at[1][0] > 0,
            "the MTP block drafted nothing beside DFlash in {backend}: {:?}",
            runs[1].2
        );
        assert_fused_same(&runs[0].3, &runs[1].3, &format!("{backend}, DFlash and MTP together"));
    }
    {
        // Three parts of 8 layers are 0..2, 2..5 and 5..8: layer 1 is on the first part,
        // layer 5 on the last, and the middle part has no target layer.
        let file = dflash_file_with(&format!("layers-three-{backend}"), &[1, 5], None);
        let three = vec![D::open(0), D::open(1), D::open(0)];
        let mut runs = Vec::new();
        for (name, devices, placement) in [
            ("one card", vec![D::open(0)], Placement::One),
            ("three parts", three, Placement::Layers),
        ] {
            let (runtime, model, watch) = start_dflash_place_with(
                devices,
                placement,
                &path,
                file.clone(),
                (MAX_ROWS, CELLS),
                8,
            );
            warm(&model);
            runtime.measure_drafts(Some((DrafterKind::Dflash, 3)));
            let text = ask(&runtime, 400, &prompts[0], 18);
            let fused = take_fused(&watch);
            runtime.shutdown();
            runs.push((name, text, fused));
        }
        assert_eq!(runs[0].1, runs[1].1, "the text on three parts, {backend}");
        assert_fused_same(&runs[0].2, &runs[1].2, &format!("{backend}, three parts"));
    }
}

/// The tier of experts says every 64 steps what its RAM slots spare, on the thread that ended the
/// step, and the conductor weighs the prompt cache's conversations against them and tells the books
/// (`PinnedRam::set_kept`); the books' claim of the machine follows the tier, whose hook takes the
/// feed lock. When the weighing ran on the device's thread under that lock, the nested lock
/// deadlocked it (#361, #374). The prompts fill the pool's pages so that the prefix cache moves some
/// to RAM, whose conversations then count above the tier, and reads them back from there.
#[test]
fn the_device_thread_does_not_deadlock_when_the_tier_weighs_its_ram() {
    use std::sync::atomic::{AtomicU64, Ordering};
    if !enabled() {
        return;
    }
    const PIECE: usize = 1 << 20;
    let available = Arc::new(AtomicU64::new(64 << 30));
    let ms = Arc::new(AtomicU64::new(0));
    let follows = Arc::new(AtomicU64::new(0));
    let rule = Rule {
        reserve: 64 << 20,
        speed: 0,
        latency: Duration::ZERO,
        piece: PIECE as u64,
        calm: Duration::from_secs(1),
        most: 64 << 20,
        ..Rule::default()
    };
    let machine = {
        let (available, ms, follows) = (available.clone(), ms.clone(), follows.clone());
        Machine::new(
            rule,
            move || {
                follows.fetch_add(1, Ordering::SeqCst);
                Some(available.load(Ordering::SeqCst))
            },
            move || Duration::from_millis(ms.load(Ordering::SeqCst)),
        )
    };
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::BF16);
    let (runtime, model) = start_following(&path, Placement::One, 16, &machine, PIECE, 64 << 20);
    warm(&model);
    let followed = follows.load(Ordering::SeqCst);
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| prompt(300, 30 + i)).collect();
    let mut first = None;
    let mut id = 0;
    for p in &prompts {
        id += 1;
        ms.fetch_add(50, Ordering::SeqCst);
        let said = ask(&runtime, id, p, 8);
        if first.is_none() {
            first = Some(said);
        }
    }
    // The first prompt's pages went to RAM when later prompts needed the pool's pages, and come
    // back from there.
    for p in prompts.iter().chain(prompts.iter().take(4)) {
        id += 1;
        ms.fetch_add(50, Ordering::SeqCst);
        let said = ask(&runtime, id, p, 8);
        if id > 4 && p == &prompts[0] {
            assert_eq!(Some(said), first, "the prompt from RAM answers as before");
        }
    }
    // A weighing told the books what the conversations hold, and they made the machine follow;
    // without that the deadlock path was not reached at all.
    let followed_now = follows.load(Ordering::SeqCst);
    assert!(
        followed_now > followed,
        "the weighing told the books and the machine followed: {followed} -> \
         {followed_now}"
    );
    let (_, _, ram) = model.expert_slots().expect("the parts are open");
    assert!(ram >= PIECE as u64, "the tier still holds its pieces: {ram}");
    runtime.shutdown();
}

/// The tier of experts in RAM under the runtime, on a machine whose memory the test sets:
/// when the machine runs short the tier gives its pieces back, the process's own memory falls by
/// what was given ([`own_memory`], the kernel's count: page-locked memory really went back), the
/// engine answers as before, and when memory has been free for a while the tier takes its
/// pieces again. The model's experts are BF16: every expert VRAM holds keeps a slot in the
/// tier too (a wide step reads one beyond f16 there), so the tier is far above its floor and
/// the experts' VRAM slots, which give the answers, stay as they are. With experts the
/// tier wants no copy of, a small model's tier is its floor and has nothing to give.
#[test]
fn the_ram_tier_gives_its_memory_back_to_the_system_and_takes_it_again() {
    use std::sync::atomic::{AtomicU64, Ordering};
    if !enabled() {
        return;
    }
    const PIECE: usize = 1 << 20;
    let available = Arc::new(AtomicU64::new(64 << 30));
    let ms = Arc::new(AtomicU64::new(0));
    let rule = Rule {
        reserve: 64 << 20,
        speed: 0,
        latency: Duration::ZERO,
        piece: PIECE as u64,
        calm: Duration::from_secs(1),
        most: 64 << 20,
        ..Rule::default()
    };
    let machine = {
        let (available, ms) = (available.clone(), ms.clone());
        Machine::new(
            rule,
            move || Some(available.load(Ordering::SeqCst)),
            move || Duration::from_millis(ms.load(Ordering::SeqCst)),
        )
    };
    let look = || {
        ms.fetch_add(50, Ordering::SeqCst);
        machine.look().expect("the machine says what it has")
    };
    let prompt = prompt(21, 3);
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::BF16);
    let (runtime, model) = start_following(&path, Placement::One, 16, &machine, PIECE, 0);
    ask(&runtime, 1, &prompt, 24);
    warm(&model);
    let want = ask(&runtime, 2, &prompt, 24);
    let (_, slots, whole) = model.expert_slots().expect("the parts are open");
    assert!(whole >= 8 * PIECE as u64, "a tier of several pieces: {whole}");
    let before = own_memory();

    // The machine runs short of memory.
    available.store(0, Ordering::SeqCst);
    for _ in 0..100 {
        if look().owed == 0 {
            break;
        }
    }
    let (_, slots_low, low) = model.expert_slots().expect("the parts are open");
    let after = own_memory();
    eprintln!(
        "RES the RAM tier went from {whole} bytes ({slots} slots) to {low} ({slots_low}); the \
         process's own memory from {before} to {after}"
    );
    assert!(low <= whole / 2 && slots_low < slots, "{whole} -> {low}, {slots} -> {slots_low}");
    assert!(
        before.saturating_sub(after) + (2 << 20) >= whole - low,
        "what the tier gave went back to the system: {before} -> {after} for {}",
        whole - low
    );
    assert_eq!(ask(&runtime, 3, &prompt, 24), want, "the answer with a small tier");

    // Memory is free again: nothing is taken at once, all of it after a while.
    available.store(64 << 30, Ordering::SeqCst);
    look();
    assert_eq!(model.expert_slots().expect("open").2, low, "not before it has been free a while");
    for _ in 0..200 {
        look();
        if model.expert_slots().expect("open").2 == whole {
            break;
        }
    }
    let (_, slots_again, again) = model.expert_slots().expect("the parts are open");
    assert_eq!((slots_again, again), (slots, whole), "the tier has its pieces again");
    assert!(own_memory() + (2 << 20) >= after + (whole - low), "and they are locked again");
    assert_eq!(ask(&runtime, 4, &prompt, 24), want, "the answer with the tier it had");
    runtime.shutdown();
}

/// The tier of experts past the memory the device reaches (#568), on one Vulkan device
/// (`ARES_TEST_VULKAN`): VRAM holds a part of the made-up model's experts and every miss is
/// uploaded, so what the tier holds decides the answers. A cap on the memory the device reaches
/// leaves the tier a few of its pieces there; the others are ordinary memory. Short prompts and
/// one read layer by layer, whose experts go through transit, get the tokens they get without the
/// cap.
#[test]
fn a_tier_past_the_devices_memory_changes_no_token_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    const PIECE: usize = 256 << 10;
    let prompts = [prompt(21, 3), prompt(300, 7), prompt(40, 9)];
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::BF16);
    let mut answers = Vec::new();
    for capped in [false, true] {
        let devices = vec![device.clone()];
        let gguf = Gguf::open(&path).unwrap();
        let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
        let mut opts = options(Placement::One, n_layer, 16, MAX_ROWS, 32);
        (opts.pass_rows, opts.serve, opts.reserve) = (256, Serve::Stream, None);
        // 24 MiB are what a step of 8 rows can pick, of 36 MiB.
        (opts.slot_bytes, opts.ram_piece) = (Some(28 << 20), Some(PIECE));
        let tokenizer = byte_tokenizer(None);
        let inner = Arc::new(Mixture::new(gguf, tokenizer, "made", &devices, opts, CELLS).unwrap());
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            ..RuntimeConfig::default()
        };
        let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
        let mut gpu = GpuConfig::new(&config, &*model);
        // Past what the engine needs to run the cap leaves staging and a few pieces.
        gpu.ram_visible = capped.then_some(gpu.ram_limit + (12 << 20));
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        let (vram, ram, bytes) = inner.expert_slots().expect("the parts are open");
        assert!(vram < inner.shape().n_layer() * inner.shape().experts().count, "{vram} slots");
        let (ordinary, past) = inner.ordinary_slots().expect("the parts are open");
        inner.take_store_stats();
        let said: Vec<_> = (1..)
            .zip(prompts.iter().chain(&prompts))
            .map(|(id, p)| ask(&runtime, id, p, 24))
            .collect();
        let stats = inner.take_store_stats().expect("the parts are open");
        runtime.shutdown();
        eprintln!(
            "RES capped {capped}: {vram} slots in VRAM, {ram} in RAM ({bytes} bytes), {ordinary} of \
             them in {past} bytes the device does not reach; {} uploads, {} into transit, {} \
             through staging, {} loans of VRAM",
            stats.uploads, stats.transit_uploads, stats.staged_uploads, stats.scratch_loans
        );
        assert_eq!((ordinary > 0, stats.staged_uploads > 0), (capped, capped));
        assert!(stats.transit_uploads > 0, "a prompt was read layer by layer");
        answers.push((ram, said));
    }
    assert_eq!(answers[0], answers[1], "as many slots, and the same tokens");
}

/// [`start`] for a model that keeps the usage profile of its experts in
/// `dir`, whose misses are all uploaded (the CPU's arithmetic is not the
/// device's, and a run that misses less would compute other experts there).
fn start_profiled(placement: Placement, dir: &std::path::Path) -> (Runtime, Arc<Mixture>) {
    start_stoppable(placement, dir, Arc::default())
}

/// [`start_profiled`] for a model whose fills of the tiers end once `stop` is
/// set ([`Mixture::with_stop`]).
fn start_stoppable(
    placement: Placement,
    dir: &std::path::Path,
    stop: Arc<AtomicBool>,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    let gguf = Gguf::open(gguf_path(1)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, 16, MAX_ROWS, MAX_ROWS);
    opts.serve = Serve::Stream;
    let inner = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS)
        .unwrap()
        .with_usage_profile(dir, Arc::new(|line| eprintln!("LOG {line}")))
        .with_stop(stop);
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        ..RuntimeConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// The usage profile of the experts outlives the engine: the first engine has
/// none and writes it when it goes, the next one fills its tiers from it before
/// the first step (in every placement, both devices on every layer
/// included, where an expert's heat is its owner's) and answers as the first
/// did. What the store keeps of an idle engine changes no answer.
#[test]
fn the_usage_profile_outlives_the_engine_and_fills_the_tiers() {
    use ares_model::mixture::{IDLE_AFTER, ProfileFound};
    if !enabled() {
        return;
    }
    let prompt = prompt(40, 5);
    for placement in placements() {
        let dir =
            PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4rt-usage-{placement:?}"));
        let _ = std::fs::remove_dir_all(&dir);
        let profiles = || std::fs::read_dir(&dir).map_or(0, |entries| entries.count());

        let (runtime, model) = start_profiled(placement, &dir);
        let report = model.serving().expect("the model keeps a profile");
        assert_eq!(report.found, ProfileFound::None, "{placement:?}");
        assert!(report.filled.is_none());
        assert_eq!(profiles(), 0, "nothing is written before a step ran");
        let first = ask(&runtime, 1, &prompt, 16);
        // Nothing runs for a while: the keeper fills what is empty.
        std::thread::sleep(IDLE_AFTER + Duration::from_millis(500));
        let usage = model.usage_stats().expect("the model keeps a profile");
        eprintln!("RES {placement:?}: after the first answer and a second of nothing: {usage:?}");
        assert_eq!(ask(&runtime, 3, &prompt, 16), first, "{placement:?}: after the idle time");
        runtime.shutdown();
        drop(runtime);
        drop(model);
        assert_eq!(profiles(), 1, "{placement:?}: the engine wrote its profile when it went");

        let (runtime, model) = start_profiled(placement, &dir);
        let report = model.serving().expect("the model keeps a profile");
        let ProfileFound::Found { known } = report.found else {
            panic!("{placement:?}: {report:?}");
        };
        let (filled, took) = report.filled.expect("the tiers were filled");
        eprintln!("RES {placement:?}: {known} experts known, filled {filled:?} in {took:?}");
        assert!(known > 0 && filled.vram > 0, "{placement:?}: {filled:?}");
        assert_eq!(filled.dropped, 0);
        let usage = model.usage_stats().unwrap();
        assert!(usage.vram.0 as u64 >= filled.vram, "{placement:?}: {usage:?}");
        model.take_store_stats();
        let again = ask(&runtime, 2, &prompt, 16);
        assert_eq!(again, first, "{placement:?}: the same answer from tiers that were filled");
        let stats = model.take_store_stats().unwrap();
        assert_eq!(stats.miss_from_disk, 0, "{placement:?}: the profile had what it used");
        runtime.shutdown();
        drop(runtime);
        drop(model);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A stop of the model's owner ends the fills of the tiers: a fill from the
/// profile that finds it set reads nothing, and an idle engine fills nothing
/// either (what a server that stops while its model loads needs: the stop does
/// not wait for the drive). The answers stay what they were.
#[test]
fn a_stop_ends_the_fills_of_the_tiers() {
    use ares_model::mixture::{IDLE_AFTER, ProfileFound};
    if !enabled() {
        return;
    }
    let prompt = prompt(40, 5);
    let placement = Placement::One;
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-usage-stop");
    let _ = std::fs::remove_dir_all(&dir);
    let (runtime, model) = start_profiled(placement, &dir);
    model.serving().expect("the model keeps a profile");
    let first = ask(&runtime, 1, &prompt, 16);
    runtime.shutdown();
    drop(runtime);
    drop(model);

    let stop = Arc::new(AtomicBool::new(true));
    let (runtime, model) = start_stoppable(placement, &dir, stop);
    let report = model.serving().expect("the model keeps a profile");
    assert!(matches!(report.found, ProfileFound::Found { .. }), "{report:?}");
    let (filled, _) = report.filled.expect("the fill was asked");
    assert_eq!((filled.reads, filled.vram, filled.ram), (0, 0, 0), "{filled:?}");
    std::thread::sleep(IDLE_AFTER + Duration::from_millis(500));
    let usage = model.usage_stats().expect("the model keeps a profile");
    assert_eq!(usage.idle.reads, 0, "nothing is filled while nothing runs: {usage:?}");
    assert_eq!(ask(&runtime, 2, &prompt, 16), first, "the same answer from empty tiers");
    runtime.shutdown();
    drop(runtime);
    drop(model);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The MTP block in the model file (what `--drafters mtp` reads) drafts as
/// the block of a file of its own does, and with a draft vocabulary every
/// draft is a token of it (the head view, which the model's own head reads in
/// its order too); drafts change no token either way.
#[test]
fn the_mtp_block_of_the_model_file_and_a_draft_vocabulary_change_no_token() {
    if !enabled() {
        return;
    }
    let seed = 2;
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4rt-{seed}-mtp.gguf"));
    std::fs::write(&path, model(seed).bytes_with_mtp((GgmlType::IQ2_S, GgmlType::Q2_0)))
        .expect("the test directory is writable");
    let mut repeats = prompt(12, 5);
    repeats.extend_from_within(..);
    let placement = Placement::One;
    let (runtime, plain_model) = start(seed, placement, 16, RuntimeConfig::default());
    warm(&plain_model);
    let plain = ask(&runtime, 1, &repeats, 80);
    runtime.shutdown();
    drop(plain_model);

    // The block of the model file.
    let config = RuntimeConfig { window_rows: 8, ..RuntimeConfig::default() };
    let (runtime, drafting) =
        start_with(&path, Some(&path), placement, 16, config.clone(), MAX_ROWS, Cache::On);
    warm(&drafting);
    let with_block = ask(&runtime, 1, &repeats, 80);
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    runtime.shutdown();
    drop(drafting);
    eprintln!(
        "RES the block of the model file: {} links in {} steps, draft rows {}, accepted {}",
        counters.model_draft_links,
        counters.model_draft_steps,
        counters.draft_rows,
        counters.drafts_accepted
    );
    assert!(counters.model_draft_links > 0, "the block of the model file drafted nothing");
    assert_eq!(with_block, plain, "the block of the model file changed the text");

    // A draft vocabulary of every third token.
    let vocabulary: Vec<u32> = (0..model(seed).shape.n_vocab as u32).step_by(3).collect();
    let devices = open_devices(placement);
    let gguf = Gguf::open(gguf_path(seed)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let opts = options(placement, n_layer, 16, MAX_ROWS, MAX_ROWS);
    let inner = open_mixture(gguf, Some(&draft_path(seed)), &devices, opts, CELLS)
        .with_draft_vocabulary(&vocabulary)
        .expect("a draft vocabulary");
    let inner = Arc::new(inner);
    let config = RuntimeConfig {
        pages: 16,
        cells_per_page: 128,
        max_slots: SLOTS,
        window_rows: 8,
        ..config
    };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
    pages_are_planned(&inner);
    warm(&inner);
    inner.take_mtp_chains();
    let with_vocabulary = ask(&runtime, 1, &repeats, 80);
    let chains = inner.take_mtp_chains();
    let report = inner.mtp_report().expect("the model has an MTP block");
    runtime.shutdown();
    let drafts: Vec<u32> = chains.iter().flat_map(|c| c.drafts.iter().copied()).collect();
    eprintln!(
        "RES a draft vocabulary of {} tokens: {} chains, {} drafts; the block keeps {} rows of \
         the embedding table ({} B)",
        vocabulary.len(),
        chains.len(),
        drafts.len(),
        report.kept_rows,
        report.kept_bytes
    );
    assert_eq!(report.kept_rows as usize, vocabulary.len());
    assert!(!drafts.is_empty(), "the block drafted nothing with a draft vocabulary");
    assert!(drafts.iter().all(|t| vocabulary.contains(t)), "a draft outside the vocabulary");
    assert_eq!(with_vocabulary, plain, "drafts from a draft vocabulary changed the text");
}

/// The questions the server's tests ask Qwen4-35B-A3B, as prompts of its own template with
/// thinking off.
fn qwen4_prompts(gguf: &Gguf) -> Vec<Vec<u32>> {
    let tokenizer = ares_tokenizer::Tokenizer::from_gguf(gguf).expect("the tokenizer");
    let options = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: false,
        ..ChatOptions::default()
    };
    let special = ares_tokenizer::EncodeOptions { add_special: true, parse_special: true };
    [
        "Erkl\u{e4}re in drei S\u{e4}tzen, warum der Himmel blau ist.",
        "Explain in three sentences why the sky is blue.",
        "Explain in three sentences how a hash table works.",
    ]
    .into_iter()
    .map(|question| {
        let message = ares_tokenizer::Message::new("user", question);
        let text = tokenizer.render_chat(&[message], &[], &options).expect("the template");
        tokenizer.encode(text, special)
    })
    .collect()
}

/// How far the greedy answers of the real Qwen4-35B-A3B may be from the reference's, read along
/// the answer: three answers of 96 tokens, 288 tokens, in one placement. Distances are how far a
/// token is below the reference's most likely one, in its logits (natural log-probability).
struct Drift {
    /// The furthest a token may be.
    furthest: f32,
    /// How many may be further than [`FAR`].
    far: usize,
    /// How many may be other than the reference's most likely, of a hundred.
    other: usize,
}

/// A distance that few tokens pass: most of those that part are 0.1 to 1.1 below.
const FAR: f32 = 1.5;

/// **Measured bounds, not near ties**: the device's answers to this model are not the reference's
/// up to near ties (`LOGIT_ERROR`), because its rounding grows over the 40 layers four times as
/// far as over Flash-Next's 48. They hold the drift where it was measured, with room for its
/// spread, so that a change that moves it further fails. Measured 2026-12-27 with UD-Q4_K_XL on an
/// RTX 5060 Ti (`docs/dev/experiments/qwen4-35b.md`, "The drift test measured anew"):
///
/// - With every miss uploaded a build writes the same answers in every run, and another build
///   others: 17 and 20 of 288 tokens other than the most likely, none and two of them far, the
///   furthest 1.31 and 2.23 below.
/// - Where the CPU computes a share, which misses it takes goes by the time, and every run differs:
///   over 57 runs 7 to 23 other tokens, 14 in the mean, at most four of them far, the furthest
///   4.49 below.
///
/// A lost share of the CPU's fails by the far tokens (nine), n-gram rows of which every second is
/// lost by the others (35 with every miss uploaded).
fn qwen4_drift_allowed(serve: Serve) -> Drift {
    match serve {
        Serve::Stream => Drift { furthest: 3.0, far: 4, other: 10 },
        _ => Drift { furthest: 6.0, far: 5, other: 10 },
    }
}

/// Qwen4-35B-A3B (`ARES_TEST_QWEN4_35B`, the first part of its file) through the runtime, in
/// one placement, with every expert that has no slot uploaded and with the CPU computing its
/// share: the greedy answers to the questions of the server's tests stay within the drift from
/// the CPU reference measured when the model came (not within near ties of it), read along the
/// answer: [`qwen4_drift_allowed`] says how far for each way to serve a miss. All are read
/// before it fails, so a failure says everything. Only some of its experts have a slot: the rest
/// come from the file as the steps pick them. Each layer against the reference:
/// `qwen4exp_device`, `every_layer_of_a_real_model_against_the_reference`; answers judged by
/// near ties: `qwen4exp_35b`, `answers_of_an_engine_are_the_references_up_to_near_ties`.
fn qwen4_35b_answers_within_the_measured_drift(placement: Placement) {
    if !enabled() {
        return;
    }
    if !placements().contains(&placement) {
        eprintln!("skipped: no second device");
        return;
    }
    let Some(path) = std::env::var_os("ARES_TEST_QWEN4_35B").map(PathBuf::from) else {
        eprintln!("skipped: set ARES_TEST_QWEN4_35B to the first part of Qwen4-35B-A3B's file");
        return;
    };
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w).keep_residual(false);
    let prompts = qwen4_prompts(&gguf);
    let answered = 96;
    let mut too_far = Vec::new();
    for serve in [Serve::Stream, Serve::Measured] {
        let what = format!("{placement:?}, {serve:?}");
        let devices = open_devices(placement);
        let mut opts = options(placement, c.n_layer, 16, MAX_ROWS, MAX_ROWS);
        // The model's own sizes decide the slots; a step's misses come from the file.
        (opts.reserve, opts.serve, opts.cpu_workers) = (None, serve, None);
        let started = std::time::Instant::now();
        let inner = Arc::new(
            Mixture::new(
                Gguf::open(&path).unwrap(),
                byte_tokenizer(None),
                "made",
                &devices,
                opts,
                CELLS,
            )
            .expect("the model opens"),
        );
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: SLOTS,
            ..RuntimeConfig::default()
        };
        let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::Off));
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 2 << 30;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        let loaded = started.elapsed().as_secs_f64();
        let (mut furthest, mut far, mut other, mut tokens) = (0.0f32, 0usize, 0usize, 0usize);
        for (i, prompt) in prompts.iter().enumerate() {
            let answer = ask(&runtime, 1 + i as u64, prompt, answered);
            let all: Vec<u32> = prompt.iter().chain(&answer).copied().collect();
            let window = reference
                .window(&SequenceState::new(&c), &all, LogitRows::All)
                .expect("the prompt and the answer");
            for (at, &token) in answer.iter().enumerate() {
                let logits = window.logits_of(prompt.len() - 1 + at).unwrap();
                let best = logits.iter().copied().fold(f32::MIN, f32::max);
                let behind = best - logits[token as usize];
                tokens += 1;
                if behind > 0.0 {
                    other += 1;
                    far += usize::from(behind > FAR);
                    furthest = furthest.max(behind);
                    eprintln!(
                        "  {what}, question {i}: token {at} {behind:.3} below the most likely"
                    );
                }
            }
        }
        let stats = inner.take_store_stats().expect("the parts are open");
        eprintln!(
            "RES {what}: loaded in {loaded:.1} s, {} picks, {} hits, answers in {:.1} s",
            stats.picks,
            stats.hits,
            started.elapsed().as_secs_f64() - loaded
        );
        runtime.shutdown();
        let drift = format!(
            "{what}: {other} of {tokens} tokens other than the reference's most likely, {far} of \
             them more than {FAR} below it, the furthest {furthest:.3}"
        );
        eprintln!("TIE {drift}");
        let allowed = qwen4_drift_allowed(serve);
        if furthest > allowed.furthest || far > allowed.far || other * 100 > allowed.other * tokens
        {
            too_far.push(format!(
                "{drift}; allowed are {} %, {} and {}",
                allowed.other, allowed.far, allowed.furthest
            ));
        }
    }
    assert!(too_far.is_empty(), "{too_far:#?}");
}

#[test]
fn qwen4_35b_answers_within_the_measured_drift_from_the_reference_on_one_device() {
    qwen4_35b_answers_within_the_measured_drift(Placement::One);
}

#[test]
fn qwen4_35b_answers_within_the_measured_drift_from_the_reference_by_layers() {
    qwen4_35b_answers_within_the_measured_drift(Placement::Layers);
}

#[test]
fn qwen4_35b_answers_within_the_measured_drift_from_the_reference_on_shared_layers() {
    qwen4_35b_answers_within_the_measured_drift(Placement::Shared);
}

/// The token that marks the sequence whose record [`Misplaced`] moves: no prompt of [`prompt`]
/// holds it (they are 10 to 89).
const MISPLACED: u32 = 7;

/// A device part of the model's that is handed a record that puts one sequence a cell before
/// where it is, as a conductor that lost track of the sequence would write it: the sequence
/// whose prompt holds [`MISPLACED`], in the step of it that `watch` names. Every part is
/// handed the same record, so the parts of a split agree; the model's own check of the n-gram
/// feed finds the sequence wrong.
struct Misplaced {
    part: Box<dyn DeviceModel>,
    watch: FaultWatch,
    bytes: Vec<u8>,
}

impl DeviceModel for Misplaced {
    fn logits_per_row(&self) -> u32 {
        self.part.logits_per_row()
    }
    fn enqueue(&mut self, step: &StepContext<'_>) -> Result<Option<Logits>, ModelError> {
        let mut due = Vec::new();
        self.watch.step(&step.record, &mut due);
        let Some(fault) = due.first() else { return self.part.enqueue(step) };
        let record = &step.record;
        let segment = (0..record.segments())
            .find(|i| record.segment(*i).slot == fault.slot)
            .expect("the watch names a sequence of the step");
        let pos0 = record.segment(segment).pos0;
        assert!(pos0 > 0, "a sequence moved a cell back starts after cell 0");
        self.bytes.clear();
        self.bytes.extend_from_slice(record.bytes());
        RecordView::set_segment_start(&mut self.bytes, segment, pos0 - 1);
        let moved = RecordView::new(&self.bytes).expect("the record is whole");
        self.part.enqueue(&StepContext { record: moved, ..*step })
    }
    fn wait(&mut self, end: &ares_cuda::Event) -> Result<(), ModelError> {
        self.part.wait(end)
    }
    fn wait_sharing(
        &mut self,
        end: &ares_cuda::Event,
        share: &std::sync::atomic::AtomicU32,
    ) -> Result<(), ModelError> {
        self.part.wait_sharing(end, share)
    }
    fn picked(&mut self, picks: &[Pick]) {
        self.part.picked(picks)
    }
    fn logit_tokens(&self) -> ares_cuda::DevicePtr {
        self.part.logit_tokens()
    }
    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.part.model_drafts()
    }
    fn transfer(
        &mut self,
        cx: &TransferContext<'_>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        self.part.transfer(cx, item)
    }
    fn tower(&mut self, stream: &ares_cuda::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        self.part.tower(stream, job)
    }
    fn graph_counts(&self) -> ares_runtime::GraphCounts {
        self.part.graph_counts()
    }
    fn model_draft_ms(&mut self) -> f64 {
        self.part.model_draft_ms()
    }
    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        self.part.model_draft_probs(out)
    }
    fn rows_not_exact(&mut self, out: &mut Vec<u32>) {
        self.part.rows_not_exact(out)
    }
    fn sequence_faults(&mut self, out: &mut Vec<SequenceFault>) {
        self.part.sequence_faults(out)
    }
    fn paused(&self) -> bool {
        self.part.paused()
    }
    fn step_failed(&mut self, stream: &ares_cuda::Stream) {
        self.part.step_failed(stream)
    }
}

/// A sequence that a record puts somewhere else than the model has it is found wrong by the
/// n-gram feed's check, and only its request ends (#291): the requests beside it answer with
/// exactly the tokens they get alone (and as the reference does, up to a near tie), the failed
/// one gets an error, and the engine answers the next request as alone, in every placement. Until 2026-12-13 the check failed the step and took the
/// engine down. `after` 2 moves the sequence in its second window, the step after one with
/// drafts or without, whose record commits its outcome.
#[test]
fn a_sequence_the_model_finds_misplaced_ends_its_request_alone() {
    if !enabled() {
        return;
    }
    let path = gguf_path(1);
    let n_layer = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap().n_layer;
    let good = [prompt(12, 21), prompt(17, 22)];
    let mut bad = vec![MISPLACED];
    bad.extend(prompt(9, 23));
    for placement in placements() {
        let devices = open_devices(placement);
        let mut opts = options(placement, n_layer, 16, MAX_ROWS, MAX_ROWS);
        opts.part.max_slots = 3;
        let gguf = Gguf::open(&path).unwrap();
        let inner = Arc::new(
            Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap(),
        );
        let part = inner.clone();
        let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On).open(move |cx| {
            let watch = FaultWatch::new(MISPLACED, 2);
            Ok(Box::new(Misplaced { part: part.open(cx)?, watch, bytes: Vec::new() }))
        }));
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: 3,
            ..RuntimeConfig::default()
        };
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        let alone: Vec<Vec<u32>> =
            good.iter().enumerate().map(|(i, p)| ask(&runtime, 1 + i as u64, p, 12)).collect();
        warm(&inner);
        let beside: Vec<_> =
            good.iter().enumerate().map(|(i, p)| submit(&runtime, 10 + i as u64, p, 12)).collect();
        let failed = submit(&runtime, 20, &bad, 12);
        let failed = failed.recv_timeout(Duration::from_secs(300)).expect("an end in time");
        let got: Vec<Vec<u32>> = beside
            .into_iter()
            .map(|rx| rx.recv_timeout(Duration::from_secs(300)).expect("an answer").unwrap())
            .collect();
        let next = ask(&runtime, 30, &good[0], 12);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        assert_eq!(runtime.failure(), None, "{placement:?}: the engine failed");
        runtime.shutdown();
        eprintln!("MISPLACED {placement:?}: beside {got:?} (alone {alone:?}), next {next:?}");
        let error = failed.expect_err("the misplaced request fails");
        assert!(error.contains("start at cell"), "{placement:?}: {error}");
        assert_eq!(counters.requests_faulted, 1, "{placement:?}");
        for (i, answer) in got.iter().chain([&next]).enumerate() {
            let prompt = &good[i % 2];
            // The faulted sequence's step went on beside them (its feed moved, its recent
            // tokens cleared): nothing of it may reach their tokens.
            let alone = &alone[i % 2];
            let first = answer.iter().zip(alone).position(|(a, b)| a != b);
            assert_eq!(
                answer, alone,
                "{placement:?}, request {i}: not its tokens alone, first difference at {first:?}"
            );
            assert_near_the_reference(
                &format!("{placement:?}, request {i}"),
                &path,
                prompt,
                answer,
            );
        }
    }
}

/// A wide step whose rows pick a float expert beyond the range of f16 where no CPU share can
/// take it (every miss streamed, `Serve::Stream`) ends the requests whose rows picked it, with
/// an error that names the expert, and only those (#166, with #291's sequence faults): the
/// engine goes on, and the next request answers as alone. Until 2026-12-14 the refusal failed
/// the step and took the engine down. Every expert of layer 0 has a down weight of 70144
/// (BF16 0x4789), so every row of a wide step picks one: a request beside the wide one either
/// answers as alone (its steps had up to eight rows) or ends with the same error (its rows
/// were in the wide step).
#[test]
fn a_wide_step_that_picks_an_expert_beyond_f16_ends_only_its_request() {
    if !enabled() {
        return;
    }
    let mut synthetic = model(43);
    synthetic.shape.expert_ff = 64;
    let mut bytes = synthetic.bytes_with_experts(GgmlType::BF16, GgmlType::BF16);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-beyond.gguf");
    {
        std::fs::write(&path, &bytes).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        let info = gguf.tensor("blk.0.ffn_down_exps.weight").expect("layer 0 has experts");
        let per_expert = (info.size as usize) / c.experts().count;
        for expert in 0..c.experts().count {
            let at = info.offset as usize + expert * per_expert;
            bytes[at..at + 2].copy_from_slice(&0x4789u16.to_le_bytes());
        }
    }
    std::fs::write(&path, &bytes).unwrap();
    let n_layer = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap().n_layer;
    let short = prompt(6, 31);
    let wide = prompt(40, 32);
    for placement in placements() {
        let devices = open_devices(placement);
        let mut opts = options(placement, n_layer, 16, MAX_ROWS, 64);
        opts.part.max_slots = 3;
        opts.serve = Serve::Stream;
        let gguf = Gguf::open(&path).unwrap();
        let inner = Arc::new(
            Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap(),
        );
        let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::Off));
        let config = RuntimeConfig {
            pages: 16,
            cells_per_page: 128,
            max_slots: 3,
            // The warm-up's measurements are wide steps, which pick an expert beyond f16 as well:
            // a fault there fails the start (`conductor/measure.rs`).
            warm_up: false,
            ..RuntimeConfig::default()
        };
        let mut gpu = GpuConfig::new(&config, &*model);
        gpu.ram_limit += 256 << 20;
        gpu.vram_headroom = 512 << 20;
        let runtime = Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts");
        let alone = ask(&runtime, 1, &short, 8);
        let beside = submit(&runtime, 10, &short, 8);
        let failed = submit(&runtime, 11, &wide, 4);
        let failed = failed.recv_timeout(Duration::from_secs(300)).expect("an end in time");
        let beside = beside.recv_timeout(Duration::from_secs(300)).expect("an answer");
        let next = ask(&runtime, 20, &short, 8);
        let counters = runtime.snapshot().expect("the runtime is running").counters;
        assert_eq!(runtime.failure(), None, "{placement:?}: the engine failed");
        runtime.shutdown();
        let error = failed.expect_err("the wide request ends");
        eprintln!("BEYOND {placement:?}: {error}; beside {beside:?}, next {next:?}");
        assert!(
            error.contains("of layer 0") && error.contains("beyond the range of f16"),
            "{error}"
        );
        match beside {
            Ok(beside) => {
                assert_eq!(beside, alone, "{placement:?}: beside the ended request");
                assert_eq!(counters.requests_faulted, 1, "{placement:?}");
            }
            Err(e) => assert!(e.contains("beyond the range of f16"), "{placement:?}: {e}"),
        }
        assert_eq!(next, alone, "{placement:?}: the next request");
    }
}

/// [`submit_text`] with a request's `lora` selection.
fn submit_text_lora(
    runtime: &Runtime,
    id: u64,
    prompt: String,
    max_tokens: u32,
    lora: Option<Vec<LoraSelection>>,
) -> mpsc::Receiver<Result<Vec<u32>, String>> {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let sink = {
        let text = text.clone();
        EventSink::new(move |event| {
            match event {
                Event::Text(piece) => text.lock().unwrap().push_str(&piece),
                Event::Done { .. } => {
                    let _ = tx.send(Ok(tokens_of(&text.lock().unwrap())));
                }
                Event::Error(error) => {
                    let _ = tx.send(Err(error.to_string()));
                }
                Event::Logprobs(_) | Event::Progress(_) | Event::Generated(_) => {}
            }
            true
        })
    };
    runtime
        .submit(
            GenerateRequest {
                lora,
                model: "made".into(),
                prompt: Prompt::Text(prompt),
                sampling: Sampling::default(),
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
    rx
}

/// The tokens of a request that carries `lora`.
fn ask_lora(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
    lora: Option<Vec<LoraSelection>>,
) -> Vec<u32> {
    let words: Vec<String> = prompt.iter().map(|t| format!("t{t}")).collect();
    let rx = submit_text_lora(runtime, id, words.join(" "), max_tokens, lora);
    rx.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
}

/// A LoRA adapter file for the made-up mixture model at `base_path`: a rank 2 pair for a few
/// dense matrices of the model (attention, shared experts, stream mixers, the output head and
/// the token embedding).
fn write_mixture_lora(base_path: &std::path::Path) -> PathBuf {
    let base = Gguf::open(base_path).unwrap();
    let r = 2usize;
    let fill = |seed: usize, n: usize| -> Vec<f32> {
        (0..n).map(|i| 0.05 * ((((seed + i) * 7) % 11) as f32 - 5.0) / 5.0).collect()
    };
    let mut adapter = GgufBuilder::new()
        .str("general.type", "adapter")
        .str("general.architecture", "qwen4exp")
        .str("adapter.type", "lora");
    let targets = [
        "blk.3.attn_output.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.hc_attn_down.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_ffn_down.weight",
        "blk.0.hc_ffn_up.weight",
        "output.weight",
    ];
    for (i, name) in targets.iter().enumerate() {
        if let Some(tensor) = base.tensor(name) {
            let dims = tensor.dims.as_slice();
            assert_eq!(dims.len(), 2);
            let n_in = dims[0] as usize;
            let n_out = dims[1] as usize;
            let a = fill(i + 1, r * n_in);
            let b = fill(i + 3, n_out * r);
            adapter = adapter
                .tensor_f32(&format!("{name}.lora_a"), &[dims[0], r as u64], &a)
                .tensor_f32(&format!("{name}.lora_b"), &[r as u64, dims[1]], &b);
        }
    }
    let tensor = base.tensor("token_embd.weight").expect("the embedding table");
    let dims = tensor.dims.as_slice();
    let (n_embd, vocab) = (dims[0] as usize, dims[1] as usize);
    adapter = adapter
        .tensor_f32("token_embd.weight.lora_a", &[r as u64, dims[1]], &fill(101, r * vocab))
        .tensor_f32("token_embd.weight.lora_b", &[r as u64, dims[0]], &fill(103, r * n_embd));
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("q4rt-lora-adapter.gguf");
    std::fs::write(&path, adapter.build()).expect("the test directory is writable");
    path
}

/// [`start`] with LoRA adapters loaded.
fn start_lora(
    seed: u64,
    placement: Placement,
    pages: u32,
    lora: Arc<LoraSet>,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    let gguf = Gguf::open(gguf_path(seed)).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, MAX_ROWS);
    opts.part.lora = Some(lora);
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config =
        RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..RuntimeConfig::default() };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::On));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// [`start_lending`] with LoRA adapters loaded and every miss uploaded: which misses the CPU
/// computes, and rounds otherwise, would depend on the timing of the run.
fn start_lending_lora(
    path: &std::path::Path,
    placement: Placement,
    rows: u32,
    own: u32,
    lora: Arc<LoraSet>,
) -> (Runtime, Arc<Mixture>) {
    let devices = open_devices(placement);
    let gguf = Gguf::open(path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let pages = 16;
    let mut opts = options(placement, n_layer, pages, MAX_ROWS, rows);
    opts.part.own_rows = own;
    opts.part.lora = Some(lora);
    opts.serve = Serve::Stream;
    let inner =
        Arc::new(Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap());
    let config =
        RuntimeConfig { pages, cells_per_page: 128, max_slots: SLOTS, ..RuntimeConfig::default() };
    let model: Arc<dyn Model> = Arc::new(made(&inner, Cache::Off));
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 256 << 20;
    gpu.vram_headroom = 512 << 20;
    (Runtime::start_gpu(model, devices, config, gpu).expect("the runtime starts"), inner)
}

/// A prompt read in steps wider than the parts' own scratch, which run on VRAM the expert
/// slots lend, answers as it does with every step on the own scratch, with an adapter active:
/// the LoRA temporary of a lent step is its own and not the residual stream's (finding 2 of
/// the review of #443). The request scales the adapter by 32, as the scale test does, so that the
/// deltas count: a temporary written over the residual changes the reply within its first tokens
/// (3 of 16 agreed on the head the fix was made against). Every miss is uploaded, so the two
/// replies are of the same bits and all their tokens the same. (Until 2026-12-26 the CPU
/// computed the misses it had time for, and a token with 0.001 nats to the next went by that: 3
/// of 40 runs failed, and 20 of 40 once the mixers' kernels took another time.)
///
/// Only the placement on one device is held to that: with the layers on two devices the made-up
/// model's replies are not stable beyond their first tokens even between two runs of the same
/// configuration (2 to 16 tokens agree, measured at stage 3 of #443), so that placement is held
/// to the loan alone.
#[test]
fn a_lora_adapter_gives_the_same_reply_in_steps_on_lent_vram() {
    if !enabled() {
        return;
    }
    let path = gguf_path_of(1, GgmlType::BF16, GgmlType::Q4_0);
    let adapter_path = write_mixture_lora(&path);
    let base = Gguf::open(&path).unwrap();
    let set = Arc::new(LoraSet::load(&base, &[(adapter_path, 1.0)]).unwrap());
    let prompt = prompt(100, 7);
    let leading = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let scaled = || Some(vec![LoraSelection { id: 0, scale: 32.0 }]);
    // The adapter has pairs on mixer matrices, which two devices on every layer refuse
    // (`two_devices_on_every_layer_refuse_an_adapter_on_a_mixer`).
    for placement in placements().into_iter().filter(|p| *p != Placement::Shared) {
        let (runtime, model) =
            start_lending_lora(&path, placement, LENT_ROWS, LENT_ROWS, set.clone());
        let own = ask_lora(&runtime, 1, &prompt, 16, scaled());
        let loans = model.take_store_stats().expect("the parts are open").scratch_loans;
        runtime.shutdown();
        assert_eq!(loans, 0, "{placement:?}: the steps are on the own scratch");
        let (runtime, model) =
            start_lending_lora(&path, placement, LENT_ROWS, MAX_ROWS, set.clone());
        let lent = ask_lora(&runtime, 2, &prompt, 16, scaled());
        let loans = model.take_store_stats().expect("the parts are open").scratch_loans;
        runtime.shutdown();
        assert!(loans > 0, "{placement:?}: the prompt ran on no loan");
        let same = leading(&lent, &own);
        eprintln!("LENT LORA {placement:?}: {same} of {} tokens as the own scratch's", own.len());
        if placement == Placement::One {
            assert_eq!(lent, own, "{placement:?}: lent VRAM changed the reply");
        }
    }
}

/// Two devices on every layer read the stream mixers fused, which an adapter on a mixer
/// matrix rules out: the load refuses that spread by name before it allocates anything
/// (finding 5 of the review of #443), and the split by layers takes the adapter.
#[test]
fn two_devices_on_every_layer_refuse_an_adapter_on_a_mixer() {
    if !enabled() || device_count().expect("the CUDA driver") < 2 {
        return;
    }
    let seed = 11;
    let path = gguf_path(seed);
    let adapter_path = write_mixture_lora(&path);
    let set = Arc::new(LoraSet::load(&Gguf::open(&path).unwrap(), &[(adapter_path, 1.0)]).unwrap());
    let devices = open_devices(Placement::Shared);
    let gguf = Gguf::open(&path).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer;
    let mut opts = options(Placement::Shared, n_layer, 16, MAX_ROWS, MAX_ROWS);
    opts.part.lora = Some(set);
    let refused = match Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS) {
        Ok(_) => panic!("a split of every layer with an adapter on a mixer is refused"),
        Err(refused) => refused,
    };
    assert!(refused.to_string().contains("LoRA"), "{refused}");
}

/// A mixture model with a LoRA adapter: scale 0 gives the model without it, a per-request
/// scale changes the reply, the global scale of `/lora-adapters` gives the same reply for the
/// same effective configuration, and setting it back to 0 gives the plain reply again.
#[test]
fn a_lora_adapter_scales_a_mixture_and_its_cache_follows_the_scales() {
    if !enabled() {
        return;
    }
    let seed = 11;
    let base_path = gguf_path(seed);
    let adapter_path = write_mixture_lora(&base_path);
    let base = Gguf::open(&base_path).unwrap();
    let set = Arc::new(LoraSet::load(&base, &[(adapter_path, 0.0)]).unwrap());
    let prompt = prompt(12, 5);
    let plain = {
        let (runtime, _) = start(seed, Placement::One, 16, RuntimeConfig::default());
        ask(&runtime, 1, &prompt, 16)
    };
    let (runtime, _) = start_lora(seed, Placement::One, 16, set);
    assert_eq!(ask(&runtime, 2, &prompt, 16), plain, "scale 0 is the plain model");
    let scale = 32.0f32;
    let high = ask_lora(&runtime, 3, &prompt, 16, Some(vec![LoraSelection { id: 0, scale }]));
    assert_ne!(high, plain, "a request's lora scale changes the reply");
    let adapters = runtime.set_lora_adapters(&[(0, scale)]).unwrap();
    assert_eq!(adapters[0].scale, scale);
    assert_eq!(ask(&runtime, 4, &prompt, 16), high, "the global and request scales agree");
    runtime.set_lora_adapters(&[(0, 0.0)]).unwrap();
    assert_eq!(ask(&runtime, 5, &prompt, 16), plain, "scale 0 again is the plain reply");
}
