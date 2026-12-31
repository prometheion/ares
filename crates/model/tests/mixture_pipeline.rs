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
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Once};

use ares_core::{BiasOn, GgmlType};
use ares_cuda::CacheFormat;
use ares_gguf::{Gguf, TensorInfo};
use ares_gpu::Gpu;
use ares_model::architectures::ARCHITECTURES;
use ares_model::dense::reference::Trace;
use ares_model::mixture::{
    InRam, LayerOut, MixtureGpu, ModelOptions, Options, Probe, Rows, Session, SessionOptions,
    Spread, Wanted,
};
use ares_model::pipeline::shape::FeedForward;
use ares_model::pipeline::{Shape, Tensors};
use ares_model::qwen4exp::{Config, LogitRows, Reference, SequenceState, Weights};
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

/// The made-up models with experts of every architecture, and those of Mistral 5 Nano, which has no
/// row in the table yet.
fn models() -> Vec<Model> {
    let mut models = Vec::new();
    let named = ARCHITECTURES.iter().map(|architecture| architecture.name);
    for name in named {
        for case in made_up(name) {
            let dir = common::TempDir::new("mixture-suite");
            let path = dir.file("model.gguf", &case.file);
            let gguf = Gguf::open(&path).unwrap();
            let (shape, _) = case.describe(&gguf);
            if !shape.has_experts() {
                continue;
            }
            let label = format!("{name}, {}", case.name);
            models.push(Model { label, path, case, shape, _dir: dir });
        }
    }
    assert!(!models.is_empty(), "no architecture has a made-up mixture");
    models
}

impl Model {
    /// Whether devices can share every layer: each has experts, and none of them waits with a norm
    /// for the sum of all.
    fn shares_layers(&self) -> bool {
        let c = &self.shape;
        c.experts().width == c.n_embd && c.n_moe() == c.n_layer()
    }

    fn tokens(&self, n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.below(self.shape.n_vocab as u64) as u32).collect()
    }

    /// The bytes of the slots of `experts` experts in each of `layers` layers.
    fn slot_bytes(&self, gguf: &Gguf, experts: usize, layers: usize) -> u64 {
        let (_, tensors) = self.case.describe(gguf);
        let moe = tensors.layers.iter().find_map(|layer| layer.ffn.routed()).unwrap();
        let e = self.shape.experts();
        let shape = e.shape(self.shape.n_embd, moe.up.ty(), moe.down.ty());
        (experts * layers) as u64 * shape.slot_bytes().unwrap()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    One,
    Layers,
    /// By layers, with the split behind a layer that is its mixer alone.
    LayersAtMixer,
    /// Both devices on every layer.
    Shared,
}

/// The placements of a model on every backend that has a device. With `at_mixer`, a model whose
/// middle layer is its mixer alone also splits behind that layer: the test of the layers by
/// themselves, where the pending write crosses the split.
fn placements<D: TestDevice>(model: &Model, at_mixer: bool) -> Vec<Placement> {
    if D::count() < 2 {
        eprintln!("one device: the splits are not tested on {}", D::Gpu::NAME);
        return vec![Placement::One];
    }
    let mut all = vec![Placement::One, Placement::Layers];
    // A layer that is its mixer alone has no experts behind it; its write crosses the split.
    let half = model.shape.n_layer() / 2;
    if at_mixer
        && model.shape.n_layer() > half + 1
        && matches!(&model.shape.ff[half], ares_model::pipeline::shape::FeedForward::None)
    {
        all.push(Placement::LayersAtMixer);
    }
    // What two devices share a layer by is built on CUDA, as the tensor split of a dense model. Its
    // kernels wait in a step for the host, which a step split at the experts must not.
    let shares = D::TENSOR_SPLIT && !split_at_experts() && model.shares_layers();
    all.extend(shares.then_some(Placement::Shared));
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
    with_session_of::<D, R>(model, placement, experts, (8, Serve::Stream), run)
}

/// [`with_session`] with steps of up to `rows` rows, whose misses are served as `serve` says.
fn with_session_of<D: TestDevice<Gpu: MixtureGpu>, R>(
    model: &Model,
    placement: Placement,
    experts: Experts,
    (rows, serve): (u32, Serve),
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
        Placement::Layers => (c.moe_range(0..c.n_layer() / 2).len(), 1),
        Placement::LayersAtMixer => {
            let split = c.n_layer() / 2 + 1;
            (c.moe_range(0..split).len().max(c.moe_range(split..c.n_layer()).len()), 1)
        }
        Placement::One => (c.n_moe(), 1),
        Placement::Shared => (c.n_moe(), 2),
    };
    // Every row of a step of eight may pick others.
    let few = c.experts().used * 8;
    let options = SessionOptions {
        model: ModelOptions {
            part: Options {
                kv: (CacheFormat::Q8, CacheFormat::Q8),
                max_rows: rows,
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
            bounds: match placement {
                Placement::Layers => Some(vec![0, c.n_layer() / 2, c.n_layer()]),
                Placement::LayersAtMixer => Some(vec![0, c.n_layer() / 2 + 1, c.n_layer()]),
                _ => None,
            },
            // None is to be evicted between steps.
            reserve: Some(0),
            cpu_workers: Some(2),
            slot_bytes: (experts != Experts::Vram).then(|| model.slot_bytes(&gguf, few, layers)),
            serve,
            in_ram: match experts {
                Experts::InRam | Experts::InSmallRam => InRam::Always,
                _ => InRam::Never,
            },
            ..ModelOptions::default()
        },
        ram_tier: Some(match experts {
            Experts::Drive | Experts::InSmallRam => {
                let slot = model.slot_bytes(&gguf, 1, 1).next_multiple_of(4 << 10).max(64 << 10);
                (4 * c.n_moe() * owners) as u64 * slot
            }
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
        everywhere!($check, false);
    };
    ($check:ident, $at_mixer:literal) => {
        for model in &models() {
            if enabled() {
                for placement in placements::<ares_cuda::Device>(model, $at_mixer) {
                    $check::<ares_cuda::Device>(model, placement);
                }
            }
            if vulkan_enabled() {
                for placement in placements::<ares_vulkan::Device>(model, $at_mixer) {
                    $check::<ares_vulkan::Device>(model, placement);
                }
            }
        }
    };
}

/// A model whose layers no devices share, left to itself on two devices with no bounds given,
/// times its splits by layers among the layers with experts, opens at the split kept and gives
/// the reference's logits.
#[test]
fn a_model_left_to_itself_splits_by_layers_without_bounds() {
    if enabled() {
        auto_split::<ares_cuda::Device>();
    }
    if vulkan_enabled() {
        auto_split::<ares_vulkan::Device>();
    }
}

fn auto_split<D: TestDevice<Gpu: MixtureGpu>>() {
    if D::count() < 2 {
        eprintln!("skipped: two devices for the code to split the layers across");
        return;
    }
    let model = models()
        .into_iter()
        .find(|model| !model.shares_layers())
        .expect("a made-up mixture whose layers cannot all share every device");
    let gguf = Gguf::open(&model.path).unwrap();
    let (shape, tensors) = model.case.describe(&gguf);
    let devices: Vec<D> = (0..2).map(<D as TestDevice>::open).collect();
    let options = SessionOptions {
        model: ModelOptions {
            part: Options {
                kv: (CacheFormat::Q8, CacheFormat::Q8),
                max_rows: 64,
                logit_rows: 8,
                window_rows: 8,
                cells: 512,
                ..Options::default()
            },
            headroom: 512 << 20,
            spread: Spread::Auto,
            bounds: None,
            reserve: Some(0),
            cpu_workers: Some(2),
            ..ModelOptions::default()
        },
        ram_tier: Some(64 << 20),
        ..SessionOptions::default()
    };
    let mut session = Session::open(&gguf, &shape, &tensors, devices, options)
        .unwrap_or_else(|e| panic!("{}, {}: {e}", model.label, D::Gpu::NAME));
    assert!(session.placement().tensor.is_none(), "{}: split by layers", model.label);
    let trial = session.placement().layers.as_ref().expect("the split by layers is timed");
    assert!(!trial.times.is_empty(), "{}: no split was timed", model.label);
    for pair in trial.bounds.windows(2) {
        assert!(!shape.moe_range(pair[0]..pair[1]).is_empty(), "{:?}", trial.bounds);
    }
    let count = shape.experts().count as u32;
    session.fill(&mut |_| (0..count).collect()).expect("the tiers fill");
    let tokens = model.tokens(56, 29);
    let got = read(&mut session, &tokens);
    let trace = model.case.trace(&gguf, &tokens);
    let mut off: Vec<f64> = got.iter().zip(&trace.logits).map(|(g, w)| rel_l2(g, w)).collect();
    off.sort_by(f64::total_cmp);
    let (median, worst) = (off[off.len() / 2], off[off.len() - 1]);
    eprintln!(
        "RES {}, auto split {}: logits within {worst:.2e} of the reference (half within \
         {median:.2e})",
        model.label,
        D::Gpu::NAME
    );
    assert!(
        median < 4e-2 && worst < 2.0 * model.case.logits_within,
        "{}: median {median:.2e}, worst {worst:.2e}",
        model.label
    );
}

/// A bias on the logit chooses by logit plus the bias and weighs by the plain scores, through
/// the pipeline: the logits match the reference of the same description and differ from the
/// reference with the bias on the score.
#[test]
fn a_bias_on_the_logit_goes_through_the_pipeline() {
    if enabled() {
        bias_on_logit::<ares_cuda::Device>();
    }
    if vulkan_enabled() {
        bias_on_logit::<ares_vulkan::Device>();
    }
}

fn described_logits(
    gguf: &Gguf,
    shape: &Shape,
    tensors: &Tensors<'_>,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    let config = Config::from_gguf(gguf).unwrap();
    let weights = Weights::load(gguf, &config).unwrap();
    let mut state = SequenceState::new(&config);
    let window = Reference::new(&config, &weights)
        .with_feed_forward(shape, tensors)
        .forward(&mut state, tokens, LogitRows::All)
        .unwrap();
    window.logits.chunks_exact(config.n_vocab).map(<[f32]>::to_vec).collect()
}

fn bias_on_logit<D: TestDevice<Gpu: MixtureGpu>>() {
    let model = models()
        .into_iter()
        .find(|model| model.case.name.contains("root of softplus"))
        .expect("a made-up mixture with a router bias");
    let gguf = Gguf::open(&model.path).unwrap();
    let (mut shape, tensors) = model.case.describe(&gguf);
    for ff in &mut shape.ff {
        if let FeedForward::Experts(e) = ff {
            e.router.bias_on = BiasOn::Logit;
        }
    }
    let mut scored = shape.clone();
    for ff in &mut scored.ff {
        if let FeedForward::Experts(e) = ff {
            e.router.bias_on = BiasOn::Score;
        }
    }
    let tokens = model.tokens(80, 47);
    let want = described_logits(&gguf, &shape, &tensors, &tokens);
    let by_score = described_logits(&gguf, &scored, &tensors, &tokens);
    let different = want.iter().zip(&by_score).map(|(a, b)| rel_l2(a, b)).fold(0.0f64, f64::max);
    assert!(different > 1e-2, "a bias on the logit changes nothing: {different:.2e}");

    let devices: Vec<D> = vec![<D as TestDevice>::open(0)];
    let options = SessionOptions {
        model: ModelOptions {
            part: Options {
                kv: (CacheFormat::Q8, CacheFormat::Q8),
                max_rows: 64,
                logit_rows: 8,
                window_rows: 8,
                cells: 512,
                ..Options::default()
            },
            headroom: 512 << 20,
            spread: Spread::Layers,
            bounds: None,
            reserve: Some(0),
            cpu_workers: Some(2),
            ..ModelOptions::default()
        },
        ram_tier: Some(64 << 20),
        ..SessionOptions::default()
    };
    let mut session = Session::open(&gguf, &shape, &tensors, devices, options)
        .unwrap_or_else(|e| panic!("{}: {e}", D::Gpu::NAME));
    let count = shape.experts().count as u32;
    session.fill(&mut |_| (0..count).collect()).expect("the tiers fill");
    let (wide, rest) = tokens.split_at(40);
    let mut got = Vec::new();
    session.step(&[Rows { slot: 0, tokens: wide, direct: true, wanted: Wanted::Last }]).unwrap();
    got.push(session.logits(0).unwrap().to_vec());
    got.extend(read(&mut session, rest));
    let mut indices = vec![39usize];
    indices.extend(40..80);
    assert_eq!(got.len(), indices.len());
    let mut off: Vec<f64> =
        got.iter().zip(indices).map(|(got, row)| rel_l2(got, &want[row])).collect();
    off.sort_by(f64::total_cmp);
    let (median, worst) = (off[off.len() / 2], off[off.len() - 1]);
    eprintln!(
        "RES bias on the logit {}: wide and decode rows within {worst:.2e} of the reference \
         (half within {median:.2e}), {different:.2e} from a bias on the score",
        D::Gpu::NAME
    );
    assert!(
        median < 4e-2 && worst < 2.0 * model.case.logits_within,
        "{}: median {median:.2e}, worst {worst:.2e}",
        D::Gpu::NAME
    );
}

/// Both devices on every layer are refused by name where the model's experts do not allow it, and
/// left to itself such a model is split by layers.
#[test]
fn a_model_whose_layers_no_devices_share_says_why() {
    use ares_model::mixture::{DeviceMemory, Placement as Placed, TensorChoice};
    let choice = TensorChoice {
        mixer: 0,
        core_share: 0.5,
        shared_on_mixer: false,
        worker_shares: Vec::new(),
    };
    let memory = [1 << 30; 2].map(|budget| DeviceMemory::cuda(budget, 46));
    let mut refused = 0;
    for model in &models() {
        let gguf = Gguf::open(&model.path).unwrap();
        let (c, w) = model.case.describe(&gguf);
        let opts = Options { cells: 512, ..Options::default() };
        let route = ares_gpu::Route::Peer;
        let placed = Placed::tensor(&c, &w, &opts, &memory, &choice, route, &[]);
        assert_eq!(placed.is_ok(), model.shares_layers(), "{}", model.label);
        if let Err(e) = placed {
            assert!(e.to_string().contains("experts narrower than the model"), "{e}");
            refused += 1;
        }
        let by_layers = Placed::plan(&c, &w, &opts, &memory).unwrap();
        assert!(by_layers.tensor.is_none() && by_layers.devices.len() == 2);
    }
    assert!(refused > 0);
}

/// A DFlash drafter whose file names `attn_input` reads the mixed input of each target layer's
/// first mixer, not the mean of the residual's streams: its fused rows match the CPU reference's
/// with the mixed input and differ from those with the mean, for a decode step, a draft window,
/// and a prompt in several steps (including wide ones), on one device and on two devices that
/// share every layer.
#[test]
fn a_dflash_drafter_reads_the_mixed_attention_input_of_every_target_layer() {
    if enabled() {
        mixed_attention_input_taps::<ares_cuda::Device>();
    }
    if vulkan_enabled() {
        mixed_attention_input_taps::<ares_vulkan::Device>();
    }
}

fn mixed_attention_input_taps<D: TestDevice<Gpu: MixtureGpu>>() {
    use ares_gpu::DeviceBuffer as _;
    use ares_model::dflash;
    use ares_model::qwen4exp::{LogitRows, Recorder, Reference, SequenceState, Weights};
    use ares_model::synthetic::qwen4exp::Synthetic;

    let dir = common::TempDir::new("mixture-dflash-attn-tap");
    let model_path = dir.file(
        "model.gguf",
        &Synthetic::small_kernels(11).bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0),
    );
    let drafter_path = dir.file(
        "dflash.gguf",
        &common::dflash::on_device(false).str("dflash.target_feature_tap", "attn_input").build(),
    );
    let gguf = Gguf::open(&model_path).unwrap();
    let (shape, tensors) = common::described(&gguf);
    let drafter = Arc::new(dflash::File::open(&drafter_path).unwrap());
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);
    let prompt: Vec<u32> = (0..48).map(|i| ((i * 17 + 5) % config.n_vocab) as u32).collect();
    let mut recorder = Recorder::default();
    let window = reference
        .window_observed(&SequenceState::new(&config), &prompt, LogitRows::None, &mut recorder)
        .unwrap();
    let (d, streams) = (config.n_embd, config.n_stream);
    let targets = &drafter.config.target_layers;
    let draft_weights = drafter.weights().unwrap();
    let mixed_row = |layer: u32, row: usize| -> &[f32] {
        let all = recorder
            .tensor_of(Some(layer as usize), "attn_in")
            .expect("the reference records attn_in");
        &all[row * d..(row + 1) * d]
    };
    let mean_row = |layer: u32, row: usize| -> Vec<f32> {
        let r =
            window.residual_row(layer as usize - 1, row).expect("the reference keeps residuals");
        (0..d).map(|i| (0..streams).map(|s| r[s * d + i]).sum::<f32>() / streams as f32).collect()
    };
    let fused_want = |row: usize, mixed: bool| -> Vec<f32> {
        let mut taps = Vec::with_capacity(targets.len() * d);
        for &layer in targets {
            if mixed {
                taps.extend_from_slice(mixed_row(layer, row));
            } else {
                taps.extend_from_slice(&mean_row(layer, row));
            }
        }
        dflash::reference::product(&draft_weights.fc, &taps)
    };
    let rel = |a: &[f32], b: &[f32]| -> f64 {
        let off: f64 = a.iter().zip(b).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum();
        let norm: f64 = b.iter().map(|b| f64::from(*b).powi(2)).sum();
        (off / norm.max(1e-30)).sqrt()
    };
    let placements: Vec<Placement> = if D::TENSOR_SPLIT
        && D::count() >= 2
        && std::env::var_os("ARES_TEST_SPLIT_EXPERTS").is_none()
    {
        vec![Placement::One, Placement::Shared]
    } else {
        vec![Placement::One]
    };
    for placement in placements {
        let devices: Vec<D> = match placement {
            Placement::One => vec![D::open(0)],
            Placement::Shared => vec![D::open(0), D::open(1)],
            _ => unreachable!(),
        };
        let options = SessionOptions {
            model: ModelOptions {
                part: Options {
                    kv: (CacheFormat::Q8, CacheFormat::Q8),
                    max_rows: 32,
                    logit_rows: 8,
                    window_rows: 8,
                    max_slots: 2,
                    cells: 512,
                    ..Options::default()
                },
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
                reserve: Some(0),
                cpu_workers: Some(2),
                ..ModelOptions::default()
            },
            ram_tier: Some(64 << 20),
            dflash: Some(drafter.clone()),
            ..SessionOptions::default()
        };
        let mut session = Session::open(&gguf, &shape, &tensors, devices, options).unwrap();
        let count = shape.experts().count as u32;
        session.fill(&mut |_| (0..count).collect()).unwrap();
        let mut first = 0usize;
        for &(rows, direct) in &[(1usize, true), (4, false), (17, true), (26, true)] {
            let tokens = &prompt[first..first + rows];
            session.step(&[Rows { slot: 0, tokens, direct, wanted: Wanted::None }]).unwrap();
            if !direct {
                session.accept(&[rows as u32]).unwrap();
            }
            let part = session.parts().iter().find(|part| part.dflash().is_some()).unwrap();
            let drafter = part.dflash().unwrap();
            let (scratch, offset) = drafter.fused_rows();
            let mut bytes = vec![0u8; rows * d * 4];
            scratch.read(offset, &mut bytes).unwrap();
            let got: Vec<f32> =
                bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            for local in 0..rows {
                let row = first + local;
                let got_row = &got[local * d..(local + 1) * d];
                let want_mixed = fused_want(row, true);
                let want_mean = fused_want(row, false);
                let off_mixed = rel(got_row, &want_mixed);
                let off_mean = rel(got_row, &want_mean);
                assert!(
                    off_mixed < 0.03,
                    "{placement:?}, row {row}: fused rows are {off_mixed:.3} from the mixed input"
                );
                assert!(
                    off_mean > 0.05 && off_mean > 5.0 * off_mixed,
                    "{placement:?}, row {row}: fused rows are {off_mean:.3} from the mean, \
                     {off_mixed:.3} from the mixed input"
                );
            }
            first += rows;
        }
    }
}

/// The logits of every row of a text are the reference's, and the most likely token its best or
/// a near tie of it, nearly always the same.
#[test]
fn the_whole_pass_matches_the_reference() {
    everywhere!(matches_the_reference);
}

fn matches_the_reference<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    if model.case.by_layers_alone {
        return;
    }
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

/// Runs each layer from the reference's residual in front of it, and keeps how far the residual
/// behind it is from the reference's, per layer and row.
struct ByLayer<'a> {
    trace: &'a Trace,
    /// The rows of the step among the text's.
    rows: std::ops::Range<usize>,
    off: Vec<Vec<f64>>,
}

impl<'a> ByLayer<'a> {
    /// The reference's residual behind `layer` of the step's rows, and the values of a row.
    fn residual(&self, layer: usize) -> (&'a [f32], usize) {
        let hidden = &self.trace.hidden[layer];
        let wide = hidden.len() / self.trace.logits.len();
        (&hidden[self.rows.start * wide..self.rows.end * wide], wide)
    }
}

impl Probe for ByLayer<'_> {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        Some(self.residual(layer.checked_sub(1)?).0.to_vec())
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        let (want, wide) = self.residual(layer);
        let rows = out.residual.chunks_exact(wide).zip(want.chunks_exact(wide));
        self.off[layer].extend(rows.map(|(got, want)| rel_l2(got, want)));
    }
}

/// Every layer by itself, from the reference's residual in front of it, gives the reference's
/// behind it: in steps of one to eight rows and of many, with every expert in its slot, with the
/// misses brought there, and with those the CPU computes. A row whose router picks another expert
/// at a near tie is further off, and few are; a part that is wrong moves every row of its layers.
#[test]
fn every_layer_by_itself_matches_the_reference() {
    everywhere!(layers_match, true);
}

fn layers_match<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    report_failures_directly();
    let tokens = model.tokens(model.case.cells, 53);
    let trace = model.case.trace(&Gguf::open(&model.path).unwrap(), &tokens);
    let few = [vec![8; 4], vec![4; 4], vec![1; 16]].concat();
    let many = [vec![40, 16], vec![1; 8]].concat();
    for (rows, steps) in [(8, &few), (64, &many)] {
        for (experts, serve) in [
            (Experts::Vram, Serve::Stream),
            (Experts::Uploaded, Serve::Stream),
            (Experts::Uploaded, Serve::Cpu),
        ] {
            let name = format!("{}, {} {placement:?}", model.label, D::Gpu::NAME);
            let what = format!("{name}, steps of {rows} rows, {experts:?}, {serve:?}");
            say(&format!("RUN {what}"));
            let run = |session: &mut Session<'_, D::Gpu>| {
                let off = vec![Vec::new(); model.shape.n_layer()];
                let mut probe = ByLayer { trace: &trace, rows: 0..0, off };
                for rows in steps {
                    probe.rows = probe.rows.end..probe.rows.end + rows;
                    let tokens = &tokens[probe.rows.clone()];
                    let rows = Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last };
                    session
                        .step_probed(&[rows], &mut probe)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                }
                probe.off
            };
            let (off, _) = with_session_of::<D, _>(model, placement, experts, (rows, serve), run);
            let within = model.case.layers_within;
            let mut near = 0;
            let mut medians = Vec::new();
            for mut off in off {
                near += off.iter().filter(|off| **off > 2.0 * within).count();
                off.sort_by(f64::total_cmp);
                medians.push(off[off.len() / 2]);
            }
            let all = tokens.len() * model.shape.n_layer();
            eprintln!(
                "RES {what}: the layers by themselves are {} off in the middle, {near} of {all} \
                 rows by more than {:.0e}",
                medians.iter().map(|m| format!("{m:.1e}")).collect::<Vec<_>>().join(" "),
                2.0 * within
            );
            for (layer, median) in medians.iter().enumerate() {
                assert!(*median < within, "{what}: layer {layer} is {median:.1e} off");
            }
            assert!(near * 20 <= all, "{what}: {near} of {all} rows are off");
        }
    }
}

/// Writes `line` to the real stderr, which the test harness does not capture, and flushes it:
/// a test that hangs or dies before the harness prints its summary still leaves its last line.
fn say(line: &str) {
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "{line}");
    let _ = err.flush();
}

/// Writes a failed test's panic on the real stderr before it unwinds, so that it says so even
/// when other threads stand still or a drop cannot finish.
fn report_failures_directly() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            say(&format!("panicked: {info}"));
            default(info);
        }));
    });
}

/// A text read on the many-row kernels, in steps of 40 and 16 rows, and written on a token at a
/// time gives the reference's logits: with every expert in its slot, with the misses brought from
/// RAM and from the file in rounds of a layer, and with those the CPU takes of them.
#[test]
fn steps_of_many_rows_match_the_reference() {
    everywhere!(many_rows_match);
}

fn many_rows_match<D: TestDevice<Gpu: MixtureGpu>>(model: &Model, placement: Placement) {
    if model.case.by_layers_alone {
        return;
    }
    let tokens = model.tokens(model.case.cells, 41);
    let trace = model.case.trace(&Gguf::open(&model.path).unwrap(), &tokens);
    let runs = [
        (Experts::Vram, Serve::Stream),
        (Experts::Uploaded, Serve::Stream),
        (Experts::Drive, Serve::Stream),
        (Experts::Uploaded, Serve::Cpu),
    ];
    for (experts, serve) in runs {
        let run = |session: &mut Session<'_, D::Gpu>| {
            let (mut at, mut off) = (0, Vec::new());
            let ones = std::iter::repeat_n(1, tokens.len() - 56);
            for rows in [40, 16].into_iter().chain(ones) {
                let tokens = &tokens[at..at + rows];
                session
                    .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }])
                    .unwrap();
                at += rows;
                off.push(rel_l2(session.logits(0).unwrap(), &trace.logits[at - 1]));
            }
            (off, session.take_wide_stats())
        };
        let ((mut off, wide), stats) =
            with_session_of::<D, _>(model, placement, experts, (64, serve), run);
        let what =
            format!("{}, {} {placement:?}, {experts:?}, {serve:?}", model.label, D::Gpu::NAME);
        off.sort_by(f64::total_cmp);
        let (median, worst) = (off[off.len() / 2], off[off.len() - 1]);
        eprintln!(
            "RES {what}: many rows within {worst:.2e} of the reference (half of the rows within \
             {median:.2e}); {} experts missed in {} layers, {} on the CPU; {} uploads",
            wide.missing, wide.layers, wide.cpu_experts, stats.uploads
        );
        // The CPU rounds an expert's rows to eight bits where the many-row kernels keep f16.
        // A row behind a near tie is further off, as in the whole pass above, and of these ten rows
        // half may be: a made-up model moves its middle row by up to 6e-2 for what a layer rounds
        // (docs/dev/experiments/expert-kinds.md).
        let coarser = if serve == Serve::Cpu { 2.0 } else { 1.0 };
        assert!(median < 0.1 * coarser, "{what}: the median {median:.2e}");
        // The worst row gets one bound, whatever serves the experts: the worst logged is 0.26
        // (docs/dev/experiments/expert-kinds.md) and the bound stays below 0.6, well below the
        // 1.0 that all-zero logits are off relative L2.
        let within = 2.0 * model.case.logits_within;
        assert!(worst < within, "{what}: the worst {worst:.2e}");
        assert_eq!(wide.missing == 0, experts == Experts::Vram, "{what}: {wide:?}");
        assert_eq!(wide.cpu_experts > 0, serve == Serve::Cpu, "{what}: {wide:?}");
    }
}

/// On AMD's cards a decode step keeps to one stream (`ares_gpu::Device::splits_on_one_stream` says
/// why): with every expert in VRAM no layer has another stream wait, and each records the one event
/// the host reads its record by. With `ARES_TEST_HIP_SIDE_STREAMS` (`common::gpu::enabled`) a stream
/// beside the step waits for every router. HIP's calls alone are counted, so nothing is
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
    let (layers, routed) = (model.shape.n_layer() as u64, model.shape.n_moe() as u64);
    let what = format!("{}: {}", model.label, calls.line(steps as u32));
    eprintln!("RES {what}");
    if std::env::var_os("ARES_TEST_HIP_SIDE_STREAMS").is_none() {
        // What a step has beside its layers: its end, its status, the store's removals.
        assert!(calls.waits() <= steps, "{what}");
        assert!(calls.events() <= (layers + 4) * steps, "{what}");
    } else {
        assert!(calls.waits() >= routed * steps, "{what}");
        assert!(calls.events() >= 2 * routed * steps, "{what}");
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
    // The model's own file has no part in it: one round is enough, and one with experts that have
    // no gate, whose up matrix lies in the places of two.
    let gated = model.shape.experts().activation.has_gate();
    let file = Gguf::open(&model.path).unwrap();
    if gated && model.label != models()[0].label || file.architecture() != Some("qwen4exp") {
        return;
    }
    let mut made = qwen4exp::Synthetic::small_kernels(11);
    if !gated {
        (made.shape.expert_ff, made.shape.shared_ff) = (128, 128);
    }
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
        let (label, case) = ("NVFP4".into(), model.case.clone());
        let shape = case.describe(&gguf).0;
        let model = Model { label, path, case, shape, _dir: dir };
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
    // A model that spreads a rounding far does so with this one too.
    let within = if model.case.by_layers_alone { 0.15 } else { 5e-2 };
    assert!(worst < within, "{what}: {worst:.2e}");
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
        for placement in placements::<ares_cuda::Device>(model, false) {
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
