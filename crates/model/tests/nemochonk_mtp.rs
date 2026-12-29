//! The MTP block of a made-up Mistral 5 Nano (`nemochonk::synthetic`, at sizes the kernels take) on
//! the devices, held to the CPU reference (`nemochonk/reference/mtp.rs`): a layer on a plain residual
//! that starts from the state the model's head reads. The model answers with a chain of three links
//! at every step ([`Runtime::measure_drafts`]), and each link's draft is the reference's from the same
//! cells, or a near tie: behind prompts of several lengths, for one and for several sequences, after
//! chains that were cut back, behind a prompt read in passes, with K and V in RAM, and behind a
//! prompt that came from the prompt cache.
//!
//! Needs `ARES_TEST_CUDA=1` or `ARES_TEST_VULKAN=1`; the split by layers needs two devices.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ares_api::Sampling;
use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_model::mixture::{
    BlockBytes, BlockPlan, Mixture, MixtureGpu, ModelOptions, MtpDrafted, MtpWindow, Options,
    Spread, place,
};
use ares_model::nemochonk::synthetic::{Holds, Shape, Synthetic, Types};
use ares_model::nemochonk::{
    Config, LogitRows, MtpState, MtpWeights, Reference, SequenceState, Weights,
};
use ares_runtime::expert_store::Serve;
use ares_runtime::{DrafterKind, GpuConfig, Model, Runtime, RuntimeConfig};
use common::gpu::{TestDevice, enabled, vulkan_enabled};
use common::helpers::{Rng, behind_the_best};
use common::model::{Wrapped, byte_tokenizer, submit_sampled, submit_words};

mod common;

const CELLS: u32 = 1024;
const PAGES: u32 = 16;
const LINKS: u32 = 3;

/// How far behind the reference's best token, in parts of its logits' RMS, a draft may be that is a
/// near tie: the block reads the state behind the model's last layer, whose difference from the
/// reference's is that of every layer before it. A token that has nothing to do with the row is
/// about 3 behind.
const NEAR: f64 = 0.19;

/// The made-up model of the kernels' sizes, whose rows read up to 128 cells and not 32. A cell that
/// another takes the place of at a near tie of the indexer's scores then moves a row by a quarter as
/// much: with 32 the reference with llama.cpp's rounding drafts another token than the exact one in
/// up to every second link of a chain of three, behind 320 random tokens.
fn shape() -> Shape {
    Shape { top_k: 128, ..Shape::kernels() }
}

/// The files of a made-up model, of its block, and of both in one.
struct Made {
    model: PathBuf,
    block: PathBuf,
    both: PathBuf,
}

fn made() -> Made {
    let made = Synthetic { shape: shape(), seed: 8, types: Types::FloatsAndExperts };
    let write = |name: &str, holds| {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("nano-mtp-{name}.gguf"));
        made.write(&path, holds).expect("the test directory is writable");
        path
    };
    Made {
        model: write("model", Holds::Model),
        block: write("block", Holds::Block),
        both: write("both", Holds::ModelAndBlock),
    }
}

/// How a model is opened and its prompts are read.
#[derive(Clone, Copy, Debug, Default)]
struct How {
    /// Prompts layer by layer, in micro-batches of 32 rows; otherwise in steps of 32 rows.
    pass: bool,
    /// K and V of every page but the first in RAM.
    far: bool,
    /// With the prompt cache.
    cache: bool,
    /// Without the block.
    plain: bool,
    /// The cells the block's links read instead of the indexer's picks (0: the picks), and the
    /// copies of far blocks that hold them.
    window: MtpWindow,
}

/// The options of the model's parts.
fn options(how: How) -> Options {
    Options {
        kv: (CacheFormat::Q8, CacheFormat::Q8),
        max_rows: 32,
        own_rows: 32,
        logit_rows: 8,
        window_rows: 8,
        max_slots: 2,
        cells: CELLS,
        pool_pages: PAGES,
        near_pages: how.far.then_some(1),
        mtp_window: how.window,
        ..Options::default()
    }
}

/// The model of `file` on `devices`, which drafts with the block of `block` at every step.
fn start<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>(
    file: &PathBuf,
    block: &PathBuf,
    devices: Vec<D>,
    how: How,
) -> (Runtime, Arc<Mixture<D::Gpu>>) {
    let gguf = Gguf::open(file).unwrap();
    let n_layer = Config::from_gguf(&gguf).unwrap().n_layer();
    // As the server opens it: the plan knows the block before the parts take anything.
    let planned = |block: &PathBuf| {
        BlockPlan::of::<D::Gpu>(&gguf, &Gguf::open(block).unwrap()).expect("the block is read")
    };
    let mtp_block = (!how.plain).then(|| Arc::new(planned(block)));
    let opts = ModelOptions {
        part: Options { mtp_block, ..options(how) },
        headroom: 512 << 20,
        spread: Spread::Layers,
        bounds: (devices.len() > 1).then(|| vec![0, n_layer / 2, n_layer]),
        reserve: Some(0),
        cpu_workers: Some(2),
        pass_rows: if how.pass { CELLS } else { 0 },
        // Every miss uploaded: the CPU's arithmetic is another.
        serve: Serve::Stream,
        ..ModelOptions::default()
    };
    let (placement, _) = place::<D::Gpu>(&gguf, &devices, &opts).unwrap();
    let model = Mixture::new(gguf, byte_tokenizer(None), "made", &devices, opts, CELLS).unwrap();
    let model = match how.plain {
        true => model,
        false => model.with_mtp(Gguf::open(block).unwrap()).expect("the block fits"),
    };
    let model = Arc::new(model);
    let checkpoint = model.prefix_cache().expect("a mixture keeps prompts").bytes();
    let config = RuntimeConfig {
        pages: PAGES,
        cells_per_page: 128,
        max_slots: 2,
        window_rows: 8,
        warm_up: false,
        checkpoint_prompt_interval: 128,
        checkpoint_generation_interval: 128,
        cache_ram: if how.cache { 8 * checkpoint } else { 0 },
        ..Default::default()
    };
    let wrapped: Arc<dyn Model> = Arc::new(Wrapped::new(model.clone()).words().cache(how.cache));
    let mut gpu = GpuConfig::new(&config, &*wrapped);
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(wrapped, devices, config, gpu).expect("the runtime starts");
    // The pages of the model are the model's alone: the block has a pool of its own.
    for (plan, part) in placement.devices.iter().zip(model.reports()) {
        let pages = part.ledger.iter().find(|(name, _)| name == "state pages");
        let pages = pages.map(|(_, bytes)| *bytes);
        assert_eq!(pages, Some(plan.pools), "the pages of device {}, {how:?}", part.index);
    }
    // Every expert in a slot: a link leaves out what has none.
    let all = shape().n_expert as u32;
    model.fill(&mut |_| (0..all).collect()).expect("the parts are open").expect("the tiers fill");
    if !how.plain {
        runtime.measure_drafts(Some((DrafterKind::Mtp, LINKS)));
    }
    model.take_mtp_chains();
    (runtime, model)
}

fn prompt(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.below(shape().n_vocab as u64) as u32).collect()
}

fn ask(runtime: &Runtime, id: u64, prompt: &[u32], n: u32) -> common::model::Answer {
    let answer = submit_words(runtime, id, prompt, n);
    answer.recv_timeout(Duration::from_secs(300)).expect("an answer in time").unwrap()
}

/// What the reference says of the drafts of chains, link by link.
#[derive(Debug, Default)]
struct Judged {
    chains: usize,
    /// Links whose draft is the reference's, near ties of it, and others.
    same: [usize; LINKS as usize],
    near: [usize; LINKS as usize],
    far: [usize; LINKS as usize],
}

impl Judged {
    fn add(&mut self, other: &Judged) {
        self.chains += other.chains;
        for link in 0..LINKS as usize {
            self.same[link] += other.same[link];
            self.near[link] += other.near[link];
            self.far[link] += other.far[link];
        }
    }

    /// The share of the links whose draft is the reference's or a near tie.
    fn right(&self) -> f64 {
        let sum = |of: &[usize]| of.iter().sum::<usize>() as f64;
        let right = sum(&self.same) + sum(&self.near);
        right / (right + sum(&self.far)).max(1.0)
    }
}

/// The chains that `chains` made for a sequence of `tokens`, of which the last was written, against
/// the reference: it follows the model over the cells before each chain, and then the chain's own
/// drafts. A chain of another sequence is passed over by its token.
fn judge(made: &Made, chains: &[MtpDrafted], tokens: &[u32], window: MtpWindow) -> Judged {
    let (gguf, file) = (Gguf::open(&made.model).unwrap(), Gguf::open(&made.block).unwrap());
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    let head = MtpWeights::load(&file, &config).unwrap();
    let mut reference = Reference::new(&config, &weights);
    if window.cells > 0 {
        reference = reference.block_window(window.cells as usize);
    }
    let n = config.n_embd;
    let trunk = reference.window(&SequenceState::new(&config), tokens, LogitRows::None).unwrap();
    let cells = tokens.len() - 1;
    let y = &trunk.final_mix[..cells * n];
    let follow =
        reference.draft_window(&head, &MtpState::new(), y, &tokens[1..], LogitRows::None).unwrap();
    let mut judged = Judged::default();
    for chain in chains {
        // The newest token's cell; the chain's first link is the cell before it.
        let newest = chain.position as usize - 1;
        if newest == 0 || newest >= tokens.len() || tokens[newest] != chain.token {
            continue;
        }
        judged.chains += 1;
        let mut state = MtpState::new();
        reference.mtp_commit(&mut state, &follow, newest - 1).unwrap();
        let mut y = y[(newest - 1) * n..newest * n].to_vec();
        let mut token = chain.token;
        for (link, &got) in chain.drafts.iter().enumerate() {
            let window = reference.draft_window(&head, &state, &y, &[token], LogitRows::All);
            let window = window.unwrap();
            let behind = behind_the_best(window.logits_of(0).unwrap(), got);
            match behind {
                0.0 => judged.same[link] += 1,
                behind if behind <= NEAR => judged.near[link] += 1,
                _ => judged.far[link] += 1,
            }
            reference.mtp_commit(&mut state, &window, 1).unwrap();
            (y, token) = (window.state, got);
        }
    }
    judged
}

/// The least share of links that are the reference's or a near tie. A row that picks other cells or
/// another expert than the reference at a near tie is further off than one of the logits: the
/// reference with llama.cpp's rounding has 0.86 to 1 of them right behind 60 to 320 tokens, over six
/// seeds, and the devices 0.87 to 1 (measured 2026-12-29). A draft that has nothing to do with the row
/// is right once in twenty times.
const RIGHT: f64 = 0.8;

/// Every way a prompt is read and its sequence goes on, on one device and split by layers; `copies`
/// of far blocks hold a window whose cells lie in RAM, where the backend keeps some.
fn chains_are_the_references<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>(copies: u32) {
    let made = made();
    let mut wrong = Vec::new();
    for parts in 1..=D::count().min(2) {
        for (name, how) in [
            ("steps", How::default()),
            ("a pass", How { pass: true, ..How::default() }),
            ("K and V in RAM", How { far: true, ..How::default() }),
            ("a window", How { window: MtpWindow { cells: 160, copies: 0 }, ..How::default() }),
            (
                "a window in RAM",
                How { far: true, window: MtpWindow { cells: 160, copies }, ..How::default() },
            ),
        ] {
            let what = format!("{parts} device(s), {name}");
            let devices = (0..parts).map(|d| D::open(d)).collect();
            let (runtime, model) = start::<D>(&made.model, &made.block, devices, how);
            let mut all = Judged::default();
            // Shorter and longer than the 32 cells a row reads, and than a page.
            for (id, n) in [(1, 5), (2, 129), (3, 200), (4, 400)] {
                let prompt = prompt(n, 100 + id);
                let answer = ask(&runtime, id, &prompt, 24).tokens;
                let tokens: Vec<u32> = prompt.iter().chain(&answer).copied().collect();
                let judged = judge(&made, &model.take_mtp_chains(), &tokens, how.window);
                eprintln!("RES {what}, a prompt of {n}: {judged:?}");
                assert!(judged.chains >= 15, "{what}: {} chains", judged.chains);
                all.add(&judged);
            }
            // Two sequences in one step, each held to its own.
            let prompts = [prompt(47, 11), prompt(180, 12)];
            let answers =
                [5, 6].iter().zip(&prompts).map(|(id, p)| submit_words(&runtime, *id, p, 24));
            let answers: Vec<_> = answers.collect();
            let answers: Vec<Vec<u32>> = answers
                .into_iter()
                .map(|a| a.recv_timeout(Duration::from_secs(300)).unwrap().unwrap().tokens)
                .collect();
            let chains = model.take_mtp_chains();
            for (prompt, answer) in prompts.iter().zip(&answers) {
                let tokens: Vec<u32> = prompt.iter().chain(answer).copied().collect();
                // Its slot is the one whose chains start from its tokens.
                let of = |slot: u32| -> Vec<MtpDrafted> {
                    chains.iter().filter(|c| c.slot == slot).cloned().collect()
                };
                let judged = [0, 1].map(|slot| judge(&made, &of(slot), &tokens, how.window));
                let judged = judged.into_iter().max_by_key(|j| j.chains).unwrap();
                eprintln!("RES {what}, beside another, a prompt of {}: {judged:?}", prompt.len());
                assert!(judged.chains >= 15, "{what}: {} chains", judged.chains);
                all.add(&judged);
            }
            let report = model.mtp_report().expect("the model has the block");
            assert_eq!(report.index, parts as usize - 1, "the block lies beside the head");
            // What the plan counts for the block is what it took.
            let (gguf, file) = (Gguf::open(&made.model).unwrap(), Gguf::open(&made.block).unwrap());
            let device = D::open(parts - 1);
            let device = ares_gpu::device_of(&device);
            let on = (D::Gpu::multiprocessors(device), D::Gpu::frame_plan(device).unwrap());
            let planned = BlockPlan::of::<D::Gpu>(&gguf, &file).unwrap().bytes(&options(how), on);
            let took = BlockBytes {
                weights: report.weights,
                pools: report.pools,
                buffers: report.buffers,
            };
            assert_eq!(planned.unwrap(), took, "{what}: the plan of the block");
            runtime.shutdown();
            eprintln!("RES {what}, all: {:.3} right, {all:?}", all.right());
            wrong.extend((all.right() < RIGHT).then(|| format!("{what}: {all:?}")));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_chain_of_three_drafts_what_the_reference_drafts() {
    if enabled() {
        chains_are_the_references::<ares_cuda::Device>(1024);
    }
}

#[test]
fn a_chain_of_three_drafts_what_the_reference_drafts_on_vulkan() {
    if vulkan_enabled() {
        chains_are_the_references::<ares_vulkan::Device>(0);
    }
}

/// Drafts change no token of a reply, greedy or sampled with a seed, with the block in a file of its
/// own or behind the model's layers. The text repeats itself, so windows are accepted, in part or
/// whole, and the block follows them. And a prompt that comes twice starts the second time from the
/// prompt cache, the block's cells and its state with it: its chains are the reference's all the same.
/// So they are in a sequence whose cells the block wrote as it followed windows of the n-gram drafter,
/// which were accepted in part.
fn replies_are_the_same<D: TestDevice<Gpu: MixtureGpu + ares_runtime::Backend>>() {
    let made = made();
    let mut repeats = prompt(100, 21);
    repeats.extend_from_within(..);
    repeats.extend_from_within(..60);
    let seeded = Sampling { temperature: Some(0.9), seed: Some(11), ..Sampling::default() };
    for parts in 1..=D::count().min(2) {
        let run = |file: &PathBuf, block: &PathBuf, plain: bool| {
            let devices = (0..parts).map(|d| D::open(d)).collect();
            let how = How { cache: true, plain, ..How::default() };
            let (runtime, model) = start::<D>(file, block, devices, how);
            let first = ask(&runtime, 1, &repeats, 48);
            model.take_mtp_chains();
            let again = ask(&runtime, 2, &repeats, 48);
            let chains = model.take_mtp_chains();
            let sampled = submit_sampled(&runtime, 3, &repeats, 48, seeded.clone());
            let sampled = sampled.recv_timeout(Duration::from_secs(300)).unwrap().unwrap().tokens;
            // The answer once more, longer and with the drafts of earlier text, and what follows it.
            runtime.measure_drafts(None);
            let long = ask(&runtime, 4, &repeats, 160).tokens;
            let taken = runtime.snapshot().expect("the engine runs").counters.drafts_accepted;
            let mut on = repeats.clone();
            on.extend(&long[..150]);
            if !plain {
                runtime.measure_drafts(Some((DrafterKind::Mtp, LINKS)));
            }
            model.take_mtp_chains();
            let last = ask(&runtime, 5, &on, 24);
            on.extend(&last.tokens);
            let behind = (model.take_mtp_chains(), on, last.usage.cached_prompt_tokens, taken);
            runtime.shutdown();
            let replies = [first.tokens, again.tokens, sampled, long, last.tokens];
            (replies, again.usage.cached_prompt_tokens, chains, behind)
        };
        let (plain, ..) = run(&made.model, &made.block, true);
        assert_eq!(plain[0], plain[1], "a prompt from the cache has the same answer");
        for (name, file, block) in [
            ("a file of its own", &made.model, &made.block),
            ("behind the layers", &made.both, &made.both),
        ] {
            let what = format!("{parts} device(s), the block in {name}");
            let (drafted, cached, chains, behind) = run(file, block, false);
            assert_eq!(drafted, plain, "{what}: drafts changed a reply");
            assert!(cached >= 128, "{what}: {cached} tokens from the cache");
            let tokens: Vec<u32> = repeats.iter().chain(&drafted[1]).copied().collect();
            let judged = judge(&made, &chains, &tokens, MtpWindow::default());
            eprintln!(
                "RES {what}: {cached} tokens from the cache, {:.3} right, {judged:?}",
                judged.right()
            );
            assert!(judged.chains >= 20 && judged.right() >= RIGHT, "{what}: {judged:?}");
            let (chains, tokens, cached, taken) = behind;
            let judged = judge(&made, &chains, &tokens, MtpWindow::default());
            eprintln!(
                "RES {what}: behind windows of which {taken} drafts were accepted, {cached} tokens \
                 from the cache, {:.3} right, {judged:?}",
                judged.right()
            );
            assert!(taken >= 20 && cached as usize > repeats.len(), "{what}: {taken}, {cached}");
            assert!(judged.chains >= 15 && judged.right() >= RIGHT, "{what}: {judged:?}");
        }
    }
}

#[test]
fn replies_with_the_blocks_drafts_are_those_without() {
    if enabled() {
        replies_are_the_same::<ares_cuda::Device>();
    }
}

#[test]
fn replies_with_the_blocks_drafts_are_those_without_on_vulkan() {
    if vulkan_enabled() {
        replies_are_the_same::<ares_vulkan::Device>();
    }
}
