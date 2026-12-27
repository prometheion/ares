//! The suite of the mixture pipeline: every architecture of the table
//! (`ares_model::architectures`) that has made-up models with experts
//! (`ares_model::synthetic::made_up`) runs all of it, on CUDA and on Vulkan, on every placement
//! (one device, by layers, and on CUDA both devices on every layer). A model is a row here, never
//! a test.
//!
//! - the whole pass against the CPU reference, for a prompt and a text written after it;
//! - experts uploaded for a step, read where they lie in RAM and read from the file give the bits
//!   they give in VRAM;
//! - factors beside NVFP4 matrices give the bits of the same values without any;
//! - the accepted rows of a draft window give what the rows alone give;
//! - layers recorded as CUDA graphs give the bits of their launches.
//!
//! What goes through the runtime (passes layer by layer, the prompt cache, the MTP block, K and V
//! beyond VRAM) is tested in the files of the first mixture's name, `qwen4exp_*`.
//!
//! Needs `ARES_TEST_CUDA=1` or `ARES_TEST_VULKAN=1`; the splits need two devices. Lines that
//! start with `RES` are measurements.

use std::collections::BTreeMap;
use std::path::PathBuf;

use ares_core::GgmlType;
use ares_cuda::{CacheFormat, ExpertShape};
use ares_gguf::{Gguf, TensorInfo};
use ares_gpu::Gpu;
use ares_model::architectures::ARCHITECTURES;
use ares_model::mixture::{
    InRam, MixtureGpu, ModelOptions, Options, Rows, Session, SessionOptions, Spread, Wanted,
};
use ares_model::pipeline::Shape;
use ares_model::synthetic::{Case, made_up, qwen4exp};
use ares_runtime::expert_store::{Serve, StoreStats};
use common::gpu::{TestDevice, enabled, vulkan_enabled};
use common::helpers::{Rng, argmax, behind_the_best, rel_l2};

mod common;

/// A made-up mixture, its file written.
struct Model {
    label: String,
    path: PathBuf,
    case: Case,
    shape: Shape,
    _dir: common::TempDir,
}

/// The made-up models with experts of every architecture.
fn models() -> Vec<Model> {
    let mut models = Vec::new();
    for architecture in ARCHITECTURES {
        for case in made_up(architecture.name) {
            let dir = common::TempDir::new("mixture-suite");
            let path = dir.file("model.gguf", &case.file);
            let gguf = Gguf::open(&path).unwrap();
            let (shape, _) = case.describe(&gguf);
            if !shape.has_experts() {
                continue;
            }
            let label = format!("{}, {}", architecture.name, case.name);
            models.push(Model { label, path, case, shape, _dir: dir });
        }
    }
    assert!(!models.is_empty(), "no architecture has a made-up mixture");
    models
}

impl Model {
    fn tokens(&self, n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.below(self.shape.n_vocab as u64) as u32).collect()
    }

    /// The bytes of the slots of `experts` experts in each of `layers` layers.
    fn slot_bytes(&self, gguf: &Gguf, experts: usize, layers: usize) -> u64 {
        let ty = |what: &str| -> GgmlType {
            gguf.tensor(&format!("blk.0.ffn_{what}_exps.weight")).unwrap().ty
        };
        let e = self.shape.experts();
        let shape = ExpertShape {
            n_embd: self.shape.n_embd as u32,
            n_ff: e.ff as u32,
            n_experts: e.count as u32,
            top_k: e.used as u32,
            gate_ty: ty("gate"),
            down_ty: ty("down"),
        };
        (experts * layers) as u64 * shape.slot_bytes().unwrap()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    One,
    Layers,
    /// Both devices on every layer.
    Shared,
}

fn placements<D: TestDevice>() -> Vec<Placement> {
    if D::count() < 2 {
        eprintln!("one device: the splits are not tested on {}", D::Gpu::NAME);
        return vec![Placement::One];
    }
    let mut all = vec![Placement::One, Placement::Layers];
    // What two devices share a layer by is built on CUDA, as the tensor split of a dense model. Its
    // kernels wait in a step for the host, which a step split at the experts must not.
    all.extend((D::TENSOR_SPLIT && !split_at_experts()).then_some(Placement::Shared));
    all
}

/// Whether the steps on CUDA are split at the experts (`common::gpu::enabled`).
fn split_at_experts() -> bool {
    std::env::var_os("ARES_TEST_SPLIT_EXPERTS").is_some()
}

/// Where the experts lie in a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Experts {
    /// Each in a slot of its own.
    Vram,
    /// A few of them in slots, the others brought there when a step picks them, from a tier in
    /// RAM that holds them all.
    Uploaded,
    /// The same, read where they lie in RAM.
    InRam,
    /// Uploaded, with a tier in RAM of four experts a layer: most come from the file.
    Drive,
    /// Read where they lie in RAM, with that small tier: what is read there gives way to other
    /// experts inside a step.
    InSmallRam,
}

/// Runs `run` on a session of the model placed as `placement` with its experts where `experts`
/// says, and returns what it gives with what the store counted.
fn with_session<D: TestDevice<Gpu: MixtureGpu>, R>(
    model: &Model,
    placement: Placement,
    experts: Experts,
    run: impl FnOnce(&mut Session<'_, D::Gpu>) -> R,
) -> (R, StoreStats) {
    let gguf = Gguf::open(&model.path).unwrap();
    let (shape, tensors) = model.case.describe(&gguf);
    let c = &shape;
    let devices: Vec<D> = match placement {
        Placement::One => vec![D::open(0)],
        _ => vec![D::open(0), D::open(1)],
    };
    // The layers a device has experts of, and the devices a layer's experts lie on.
    let (layers, owners) = match placement {
        Placement::Layers => (c.n_layer() / 2, 1),
        Placement::One => (c.n_layer(), 1),
        Placement::Shared => (c.n_layer(), 2),
    };
    // Every row of a step of eight may pick others.
    let few = c.experts().used * 8;
    let options = SessionOptions {
        model: ModelOptions {
            part: Options {
                kv: (CacheFormat::Q8, CacheFormat::Q8),
                logit_rows: 8,
                window_rows: 8,
                cells: 512,
                ..Options::default()
            },
            // The tests share the cards with whatever else runs.
            headroom: 512 << 20,
            spread: match placement {
                Placement::Shared => Spread::Tensor {
                    mixer: Some(0),
                    core_share: Some(0.5),
                    shared_on_mixer: Some(false),
                    worker_shares: None,
                },
                _ => Spread::Layers,
            },
            bounds: (placement == Placement::Layers).then(|| vec![0, c.n_layer() / 2, c.n_layer()]),
            // None is to be evicted between steps.
            reserve: Some(0),
            cpu_workers: Some(2),
            slot_bytes: (experts != Experts::Vram).then(|| model.slot_bytes(&gguf, few, layers)),
            serve: Serve::Stream,
            in_ram: match experts {
                Experts::InRam | Experts::InSmallRam => InRam::Always,
                _ => InRam::Never,
            },
            ..ModelOptions::default()
        },
        ram_tier: Some(match experts {
            Experts::Drive | Experts::InSmallRam => (4 * c.n_layer() * owners) as u64 * (64 << 10),
            _ => 64 << 20,
        }),
        ..SessionOptions::default()
    };
    let mut session = Session::open(&gguf, c, &tensors, devices, options).expect("the model opens");
    let count = c.experts().count as u32;
    session.fill(&mut |_| (0..count).collect()).expect("the tiers fill");
    session.take_store_stats();
    let result = run(&mut session);
    let stats = session.take_store_stats();
    (result, stats)
}

/// The logits of every row of `tokens` in steps of 8, then of 4, then a token at a time.
fn read<B: MixtureGpu>(session: &mut Session<'_, B>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let (eights, rest) = tokens.split_at(24);
    let (fours, ones) = rest.split_at(16);
    let mut logits = Vec::new();
    for tokens in eights.chunks(8).chain(fours.chunks(4)).chain(ones.chunks(1)) {
        session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::All }]).unwrap();
        logits.extend((0..tokens.len()).map(|row| session.logits(row).unwrap().to_vec()));
    }
    logits
}

/// The bits of every row of logits.
fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter().map(|row| row.iter().map(|v| v.to_bits()).collect()).collect()
}

/// Runs `$check::<Device>(model, placement)` for every model, backend and placement.
macro_rules! everywhere {
    ($check:ident) => {
        for model in &models() {
            if enabled() {
                for placement in placements::<ares_cuda::Device>() {
                    $check::<ares_cuda::Device>(model, placement);
                }
            }
            if vulkan_enabled() {
                for placement in placements::<ares_vulkan::Device>() {
                    $check::<ares_vulkan::Device>(model, placement);
                }
            }
        }
    };
}

/// The logits of every row of a text are the reference's, and the most likely token its best or
/// a near tie of it, nearly always the same.
#[test]
fn the_whole_pass_matches_the_reference() {
    everywhere!(matches_the_reference);
}

fn matches_the_reference<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    let tokens = model.tokens(model.case.cells, 9);
    let (got, _) =
        with_session::<D, _>(model, placement, Experts::Vram, |session| read(session, &tokens));
    let trace = model.case.trace(&Gguf::open(&model.path).unwrap(), &tokens);
    let (mut off, mut same) = (Vec::new(), 0);
    let mut behind = Vec::new();
    for (got, want) in got.iter().zip(&trace.logits) {
        off.push(rel_l2(got, want));
        same += usize::from(argmax(got) == argmax(want));
        behind.push(behind_the_best(want, argmax(got)));
    }
    let what = format!("{}, {} {placement:?}", model.label, D::Gpu::NAME);
    off.sort_by(f64::total_cmp);
    let (median, worst) = (off[off.len() / 2], off[off.len() - 1]);
    let furthest = behind.iter().copied().fold(0.0f64, f64::max);
    eprintln!(
        "RES {what}: logits within {worst:.2e} of the reference (half of the rows within \
         {median:.2e}), {same} of {} rows with its most \
         likely token, the others at most {furthest:.3} of the RMS behind it",
        got.len()
    );
    // The kernels round an expert's activations to eight bits twice, and a row that reads another
    // block than the reference at a near tie of the indexer's scores is tenths off: some rows take
    // another token near the best, but none far from it. A broken part takes any. (The pipeline
    // before it read the description gave the same numbers: docs/dev/experiments/pipelines.md.)
    // Which rows, and how far off, is the seed's: over six seeds the worst row was 0.13 to 0.38 off,
    // in every type, and at most three were beyond 0.2. Half of the rows meet no such tie: they
    // stay within 0.03, and an error of the products shows in them (docs/dev/experiments/nvfp4.md).
    let within = model.case.logits_within;
    let beyond = off.iter().filter(|off| **off > within).count();
    assert!(
        beyond * 16 <= got.len() && worst < 2.0 * within && median < 4e-2,
        "{what}: {beyond} rows beyond {within}, the worst {worst:.2e}, the median {median:.2e}"
    );
    let off = behind.iter().filter(|behind| **behind > 0.13).count();
    assert!(off * 10 <= got.len(), "{what}: the picks of {off} rows are off");
    assert!(furthest < 0.35, "{what}: a row's token is {furthest:.3} of the RMS behind");
    assert!(same * 10 >= got.len() * 8, "{what}: {same} of {} rows", got.len());
}

/// An expert that is in no slot when its layer runs is brought there from RAM or from the file, or
/// read where it lies in RAM: the logits are, to the bit, those of a run with every expert in its
/// slot.
#[test]
fn where_an_expert_lies_changes_no_bit() {
    everywhere!(experts_change_nothing);
}

fn experts_change_nothing<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    let tokens = model.tokens(56, 29);
    let run = |experts| {
        with_session::<D, _>(model, placement, experts, |s| (read(s, &tokens), s.layers_ahead()))
    };
    let ((want, _), _) = run(Experts::Vram);
    for experts in [Experts::Uploaded, Experts::InRam, Experts::Drive, Experts::InSmallRam] {
        // Vulkan's kernels read no expert beyond the slots (#214).
        if matches!(experts, Experts::InRam | Experts::InSmallRam) && !D::TENSOR_SPLIT {
            continue;
        }
        let ((got, ahead), stats) = run(experts);
        let what = format!("{}, {} {placement:?}, {experts:?}", model.label, D::Gpu::NAME);
        eprintln!(
            "RES {what}: {} of {} picks had no slot, {} uploads, {} read in RAM, \
             {} of them given way in a step, {ahead} layers ahead of the host",
            stats.picks - stats.hits,
            stats.picks,
            stats.uploads,
            stats.far_reads,
            stats.far_withdrawn_in_step
        );
        assert!(stats.picks - stats.hits > 50, "{what}: the run was to miss experts: {stats:?}");
        match experts {
            Experts::InRam => {
                assert!(stats.far_reads > 50 && stats.uploads == 0, "{stats:?}");
                // A device whose steps are split, asked to run ahead (`common::enabled`).
                let asked = split_at_experts() && ares_gpu::split_steps_run_ahead();
                assert_eq!(asked, ahead > 0, "{what}");
            }
            Experts::InSmallRam => {
                assert!(stats.far_reads > 0 && stats.far_withdrawn_in_step > 0, "{stats:?}");
            }
            _ => assert!(stats.uploads > 50 && stats.cpu_experts == 0, "{stats:?}"),
        }
        assert!(bits(&got) == bits(&want), "{what}: a logit differs from the run in VRAM");
    }
}

/// On AMD's cards a decode step keeps to one stream (`ares_gpu::Device::splits_on_one_stream` says
/// why): with every expert in VRAM no layer has another stream wait, and each records the one event
/// the host reads its record by. With `ARES_TEST_HIP_SIDE_STREAMS` (`common::gpu::enabled`) a stream
/// beside the step waits for the router of every layer. HIP's calls alone are counted, so nothing is
/// checked on NVIDIA's cards.
#[test]
fn a_step_on_one_stream_has_no_other_wait_for_it() {
    if !enabled() {
        return;
    }
    for model in &models() {
        waits_of_a_step(model);
    }
}

fn waits_of_a_step(model: &Model) {
    let tokens = model.tokens(24, 5);
    let steps = tokens.len() as u64;
    let (calls, _) =
        with_session::<ares_cuda::Device, _>(model, Placement::One, Experts::Vram, |session| {
            ares_cuda::count_hip_calls();
            ares_cuda::take_hip_calls();
            for token in &tokens {
                let rows = Rows {
                    slot: 0,
                    tokens: std::slice::from_ref(token),
                    direct: true,
                    wanted: Wanted::Last,
                };
                session.step(&[rows]).unwrap();
            }
            ares_cuda::take_hip_calls()
        });
    let Some(calls) = calls else {
        eprintln!("skipped: the calls are counted on AMD's cards");
        return;
    };
    let layers = model.shape.n_layer() as u64;
    let what = format!("{}: {}", model.label, calls.line(steps as u32));
    eprintln!("RES {what}");
    if std::env::var_os("ARES_TEST_HIP_SIDE_STREAMS").is_none() {
        // What a step has beside its layers: its end, its status, the store's removals.
        assert!(calls.waits() <= steps, "{what}");
        assert!(calls.events() <= (layers + 4) * steps, "{what}");
    } else {
        assert!(calls.waits() >= layers * steps, "{what}");
        assert!(calls.events() >= 2 * layers * steps, "{what}");
    }
}

/// An NVFP4 file stores its matrices without a factor each, and the experts without one each
/// (#471): with blocks 256 times larger and factors of 2^-8, which no kernel rounds, the logits
/// are, to the bit, those of the same values in blocks alone.
#[test]
fn the_factors_of_the_matrices_change_no_bit() {
    everywhere!(factors_change_nothing);
}

fn factors_change_nothing<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    // The model's own file has no part in it: one round is enough.
    if model.label != models()[0].label {
        return;
    }
    let mut made = qwen4exp::Synthetic::small_kernels(11);
    // No row so wide that its weights are below the smallest scale of a block without a factor.
    made.shape.n_head = 4;
    // Every tensor's values, by its name: the same in both files.
    let decoded = |factors: bool| -> BTreeMap<String, Vec<f32>> {
        let dir = common::TempDir::new("mixture-factors");
        let gguf = Gguf::open(dir.file("model.gguf", &made.bytes_in_nvfp4(factors))).unwrap();
        let values = |t: &TensorInfo| {
            let mut values = vec![0.0f32; t.dims.as_slice().iter().product::<u64>() as usize];
            ares_quant::dequantize(t.ty, gguf.data(t), &mut values).unwrap();
            values
        };
        let held = gguf.tensors().iter().filter(|t| !t.name.ends_with(".scale"));
        held.map(|t| {
            let scale = gguf.tensor(&format!("{}.scale", t.name.trim_end_matches(".weight")));
            let factor = scale.map_or(1.0, |scale| values(scale)[0]);
            (t.name.clone(), values(t).iter().map(|v| v * factor).collect())
        })
        .collect()
    };
    for ((name, with), (_, without)) in decoded(true).iter().zip(&decoded(false)) {
        assert!(with == without, "{name} is another matrix");
    }
    let run = |factors: bool, experts| {
        let dir = common::TempDir::new("mixture-factors");
        let path = dir.file("model.gguf", &made.bytes_in_nvfp4(factors));
        let gguf = Gguf::open(&path).unwrap();
        let scales = gguf.tensors().iter().filter(|t| t.name.ends_with(".scale")).count();
        assert!(scales >= made.shape.n_layer * 3, "{scales} matrices with factors");
        let shape = (ARCHITECTURES.iter().find(|a| a.name == "qwen4exp").unwrap().shape)(&gguf);
        let (label, case) = ("NVFP4".into(), model.case.clone());
        let model = Model { label, path, case, shape: shape.unwrap(), _dir: dir };
        let tokens = model.tokens(56, 31);
        with_session::<D, _>(&model, placement, experts, |s| read(s, &tokens)).0
    };
    for experts in [Experts::Vram, Experts::Uploaded] {
        let (with, without) = (run(true, experts), run(false, experts));
        assert!(with.iter().flatten().all(|v| v.is_finite()));
        assert!(bits(&with) == bits(&without), "{} {placement:?}, {experts:?}", D::Gpu::NAME);
    }
}

/// A draft window leaves the state untouched and its commit advances it by the accepted rows: the
/// logits of the accepted rows are those of the same tokens run alone, up to the rounding of the
/// 8-bit activations the rows of a step share.
#[test]
fn the_accepted_rows_of_a_draft_window_give_what_they_give_alone() {
    everywhere!(windows_equal_rows);
}

fn windows_equal_rows<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    let (text, wrong) = (model.tokens(40, 17), model.tokens(80, 18));
    let n_vocab = model.shape.n_vocab as u32;
    let run = |session: &mut Session<'_, D::Gpu>| {
        let rows = |tokens| [Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }];
        let mut alone = Vec::new();
        session.step(&rows(&text[..8])).unwrap();
        for at in 8..text.len() {
            session.step(&rows(&text[at..at + 1])).unwrap();
            alone.push(session.logits(0).unwrap().to_vec());
        }
        // The same text through windows: the newest token, the first few drafts the text's, the
        // others wrong.
        session.restart(0).unwrap();
        session.step(&rows(&text[..8])).unwrap();
        let (mut at, mut worst, mut windows) = (8, 0.0f64, 0);
        for (round, right) in [3usize, 0, 5, 1, 7, 2, 4, 0, 6].into_iter().cycle().enumerate() {
            let drafts = 1 + round % 7;
            let right = right.min(drafts);
            if at + right + 1 > text.len() {
                break;
            }
            let mut tokens = text[at..at + 1 + right].to_vec();
            tokens.extend(wrong[at..at + drafts - right].iter().map(|t| (t + 1) % n_vocab));
            let window = Rows { slot: 0, tokens: &tokens, direct: false, wanted: Wanted::All };
            session.step(&[window]).unwrap();
            for row in 0..=right {
                worst = worst.max(rel_l2(session.logits(row).unwrap(), &alone[at + row - 8]));
            }
            session.accept(&[1 + right as u32]).unwrap();
            at += 1 + right;
            windows += 1;
        }
        (at, worst, windows)
    };
    let ((at, worst, windows), _) = with_session::<D, _>(model, placement, Experts::Vram, run);
    let what = format!("{}, {} {placement:?}", model.label, D::Gpu::NAME);
    eprintln!(
        "RES {what}: {windows} windows up to cell {at}, within {worst:.2e} of the rows alone"
    );
    assert!(windows >= 8 && at >= 30, "{what}");
    assert!(worst < 5e-2, "{what}: {worst:.2e}");
}

/// Layers of decode steps that run as CUDA graphs compute what their launches compute, to the bit,
/// while the kernels of a recorded piece wait on the device for experts the host brings. On one
/// device and by layers the pieces run as graphs, and only the first steps of each shape make
/// instances. Where the steps are split at the experts (`common::gpu::enabled`) no graph may hold a
/// layer that misses one, so the experts are read where they lie in RAM and the steps run ahead of
/// the host.
#[test]
fn a_layer_in_a_graph_gives_the_bits_of_its_launches() {
    if !enabled() {
        return;
    }
    if split_at_experts() && !ares_gpu::split_steps_run_ahead() {
        eprintln!("skipped: steps that miss experts are split at them, and no graph holds them");
        return;
    }
    let experts = if split_at_experts() { Experts::InRam } else { Experts::Uploaded };
    for model in &models() {
        for placement in placements::<ares_cuda::Device>() {
            let tokens = model.tokens(64, 37);
            let run = |graphs: bool| {
                let run = |session: &mut Session<'_, ares_gpu::Cuda>| {
                    session.set_graphs(graphs);
                    let logits = bits(&read(session, &tokens));
                    let counts = session.graph_counts();
                    let sum =
                        |of: fn(&ares_runtime::GraphCounts) -> u64| counts.iter().map(of).sum();
                    let (pieces, made): (u64, u64) = (sum(|c| c.pieces), sum(|c| c.instantiated));
                    (logits, pieces, made)
                };
                with_session::<ares_cuda::Device, _>(model, placement, experts, run)
            };
            let (((launched, none, _), _), ((graphed, pieces, made), stats)) =
                (run(false), run(true));
            let what = format!("{}, {placement:?}", model.label);
            eprintln!(
                "RES graphs, {what}: {pieces} pieces, {made} instances made, {} of {} picks \
                 had no slot, {} uploads, {} read in RAM",
                stats.picks - stats.hits,
                stats.picks,
                stats.uploads,
                stats.far_reads
            );
            assert_eq!(none, 0);
            let missed = stats.uploads + stats.far_reads;
            assert!(missed > 20, "{what}: the run was to miss experts: {stats:?}");
            if placement != Placement::Shared {
                assert!(pieces > 0 && made * 4 < pieces, "{what}: {pieces} pieces, {made} made");
            }
            assert!(launched == graphed, "{what}: the logits differ with the graphs");
        }
    }
}
