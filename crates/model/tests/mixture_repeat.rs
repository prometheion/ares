//! Repeats the Qwen4 cases of `mixture_pipeline`'s `layers_match` in `Placement::Shared` on two
//! CUDA cards `ARES_REPEAT` times (1 when unset), printing a time stamp before each run so that
//! a hang names its case.
//!
//! Needs `ARES_TEST_CUDA=1` and two cards; run the test binary under the card lock.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Once;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ares_cuda::{CacheFormat, Device, Wait, device_count};
use ares_gguf::Gguf;
use ares_model::dense::reference::Trace;
use ares_model::mixture::{
    InRam, LayerOut, ModelOptions, Options, Probe, Rows, Session, SessionOptions, Spread, Wanted,
};
use ares_model::pipeline::Shape;
use ares_model::synthetic::{Case, made_up};
use ares_runtime::expert_store::{Serve, StoreStats};
use common::helpers::{Rng, rel_l2};

mod common;

/// A made-up Qwen4 mixture, its file written.
struct Model {
    label: String,
    path: PathBuf,
    case: Case,
    shape: Shape,
    _dir: common::TempDir,
}

/// The Qwen4 cases that take `Placement::Shared`: every layer has experts as wide as the model.
fn models() -> Vec<Model> {
    let mut models = Vec::new();
    for case in made_up("qwen4exp") {
        let dir = common::TempDir::new("mixture-repeat");
        let path = dir.file("model.gguf", &case.file);
        let gguf = Gguf::open(&path).unwrap();
        let (shape, _) = case.describe(&gguf);
        if !shape.has_experts()
            || shape.experts().width != shape.n_embd
            || shape.n_moe() != shape.n_layer()
        {
            continue;
        }
        let label = format!("qwen4exp, {}", case.name);
        models.push(Model { label, path, case, shape, _dir: dir });
    }
    assert!(!models.is_empty(), "no Qwen4 case takes Placement::Shared");
    models
}

impl Model {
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
enum Experts {
    Vram,
    Uploaded,
}

/// Runs `run` on a session of the model in `Placement::Shared` on two cards, with its experts
/// where `experts` says and steps of up to `rows` rows.
fn with_session<R>(
    model: &Model,
    experts: Experts,
    (rows, serve): (u32, Serve),
    run: impl FnOnce(&mut Session<'_, ares_gpu::Cuda>) -> R,
) -> (R, StoreStats) {
    let gguf = Gguf::open(&model.path).unwrap();
    let (shape, tensors) = model.case.describe(&gguf);
    let c = &shape;
    let devices = vec![
        Device::open(0, Wait::Block).expect("open device 0"),
        Device::open(1, Wait::Block).expect("open device 1"),
    ];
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
            headroom: 512 << 20,
            spread: Spread::Tensor {
                mixer: Some(0),
                core_share: Some(0.5),
                shared_on_mixer: Some(false),
                worker_shares: None,
            },
            reserve: Some(0),
            cpu_workers: Some(2),
            slot_bytes: (experts != Experts::Vram).then(|| model.slot_bytes(&gguf, few, c.n_moe())),
            serve,
            in_ram: InRam::Never,
            ..ModelOptions::default()
        },
        ram_tier: Some(64 << 20),
        ..SessionOptions::default()
    };
    let mut session: Session<'_, ares_gpu::Cuda> =
        Session::open(&gguf, c, &tensors, devices, options).expect("the model opens");
    let count = c.experts().count as u32;
    session.fill(&mut |_| (0..count).collect()).expect("the tiers fill");
    session.take_store_stats();
    let result = run(&mut session);
    let stats = session.take_store_stats();
    (result, stats)
}

/// Runs each layer from the reference's residual in front of it, and keeps how far the residual
/// behind it is from the reference's, per layer and row.
struct ByLayer<'a> {
    trace: &'a Trace,
    rows: std::ops::Range<usize>,
    off: Vec<Vec<f64>>,
}

impl<'a> ByLayer<'a> {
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

fn layers_match(model: &Model) {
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
            let what = format!(
                "model {}, placement Shared, steps of {rows} rows, {experts:?}, {serve:?}",
                model.label
            );
            say(&format!("{} START {what}", stamp()));
            let run = |session: &mut Session<'_, ares_gpu::Cuda>| {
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
            let (off, _) = with_session(model, experts, (rows, serve), run);
            let within = model.case.layers_within;
            let mut near = 0;
            let mut medians = Vec::new();
            for mut off in off {
                near += off.iter().filter(|off| **off > 2.0 * within).count();
                off.sort_by(f64::total_cmp);
                medians.push(off[off.len() / 2]);
            }
            let all = tokens.len() * model.shape.n_layer();
            for (layer, median) in medians.iter().enumerate() {
                assert!(*median < within, "{what}: layer {layer} is {median:.1e} off");
            }
            assert!(near * 20 <= all, "{what}: {near} of {all} rows are off");
        }
    }
}

#[test]
fn repeats_qwen4_shared_cases() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to repeat the Qwen4 Shared cases");
        return;
    }
    report_failures_directly();
    let cards = device_count().expect("the CUDA driver");
    assert!(cards >= 2, "Placement::Shared needs two cards, the driver reports {cards}");
    let reps = match std::env::var("ARES_REPEAT") {
        Ok(text) => text.parse::<u32>().expect("ARES_REPEAT: a number of repetitions"),
        Err(_) => 1,
    };
    let models = models();
    let started = Instant::now();
    for rep in 1..=reps {
        let begin = Instant::now();
        say(&format!("{} repeat {rep}/{reps} begins", stamp()));
        for model in &models {
            say(&format!("{} repeat {rep}/{reps} model {}", stamp(), model.label));
            layers_match(model);
        }
        say(&format!(
            "{} repeat {rep}/{reps} done in {:.2} s",
            stamp(),
            begin.elapsed().as_secs_f64()
        ));
    }
    say(&format!("{} {reps} repeats done in {:.1} s", stamp(), started.elapsed().as_secs_f64()));
}

/// The seconds since the epoch, with milliseconds.
fn stamp() -> String {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    format!("{}.{:03}", since.as_secs(), since.subsec_millis())
}

/// Writes `line` to the real stderr, which the test harness does not capture, and flushes it.
fn say(line: &str) {
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "{line}");
    let _ = err.flush();
}

/// Writes a failed test's panic on the real stderr before it unwinds.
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
