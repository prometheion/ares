//! DeepSeek-V4.1-Flash's DSpark drafter: its description, tensors by role and
//! made-up file.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::Config as MainConfig;
use ares_model::deepseek41::Error;
use ares_model::deepseek41::dspark::{
    Config, DraftTies, Reference, State, Synthetic, Weights, pick_experts, pick_token,
};
use ares_model::deepseek41::reference::{
    EngramToken, LogitRows, Reference as MainReference, Rounding, SequenceState, engram_layer,
};
use ares_model::deepseek41::synthetic::{Kind, Shape as MainShape, Synthetic as MainSynthetic};
use ares_model::deepseek41::weights::{Matrix, MoeWeights, StreamMixer, Weights as MainWeights};
use ares_model::files::FileError;

fn open(name: &str, bytes: Vec<u8>) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("dspark-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

#[test]
fn the_description_reads_its_own_file_and_the_main_file() {
    let main_gguf = open("main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main model's description");
    let drafter = Synthetic::tiny(1);
    let gguf = open("drafter", drafter.bytes());
    let c = Config::from_gguf(&gguf).expect("the drafter's description");
    assert_eq!(c.n_layer, 3);
    assert_eq!((c.n_embd, c.n_ff, c.n_vocab), (64, 18, 97));
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim, c.rope_dim), (12, 1, 40, 16));
    assert_eq!((c.rope_base, c.eps), (10_000.0, 1e-5));
    assert_eq!((c.q_lora_rank, c.output_groups, c.output_lora_rank), (20, 4, 14));
    assert_eq!((c.window, c.block), (11, 15));
    assert_eq!(c.target_layers, vec![6, 7]);
    assert_eq!((c.noise_token, c.markov_rank), (71, 30));
    assert_eq!((c.experts.count, c.experts.used, c.experts.ff), (25, 19, 18));
    assert_eq!(c.experts.shared, 1);
    assert_eq!(c.experts.weights_scale, 1.5);
    assert!(c.experts.weights_norm && c.experts.gating_func == 4);
    assert_eq!((c.hc.count, c.hc.sinkhorn_iterations), (9, 21));
    assert_eq!(c.hc.epsilon, 1e-6);
    assert!(c.hc.single_pass && c.sample_from_anchor && c.has_confidence_head);
    assert_eq!(c.clamp_exp.len(), 3);
    assert_eq!(c.clamp_shexp.len(), 3);
    c.check_main(&main).expect("the made-up drafter matches the made-up main model");

    // The main file's own DSpark description is checked.
    let mut bad_shape = MainShape::tiny();
    bad_shape.dspark.as_mut().expect("dspark").markov_rank = 31;
    let bad_gguf = open("main-markov", MainSynthetic { shape: bad_shape, seed: 1 }.bytes());
    let bad = MainConfig::from_gguf(&bad_gguf).expect("the changed main description");
    let err = c.check_main(&bad).expect_err("the Markov ranks differ");
    assert!(err.to_string().contains("Markov rank"), "{err}");

    let mut none_shape = MainShape::tiny();
    none_shape.dspark = None;
    let none_gguf = open("main-none", MainSynthetic { shape: none_shape, seed: 1 }.bytes());
    let none = MainConfig::from_gguf(&none_gguf).expect("a main model without DSpark");
    let err = c.check_main(&none).expect_err("the main model says nothing of DSpark");
    assert!(err.to_string().contains("no deepseek41.dspark"), "{err}");
}

#[test]
fn the_tensors_load_by_role_and_a_wrong_shape_is_refused_by_name() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("weights", drafter.bytes());
    let c = Config::from_gguf(&gguf).expect("the description");
    let w = Weights::load(&gguf, &c).expect("every tensor loads by its role");
    assert_eq!((w.fc.cols(), w.fc.rows()), (c.target_layers.len() * c.n_embd, c.n_embd));
    assert_eq!(w.enc_output_norm.len(), c.n_embd);
    assert_eq!(w.output_norm.len(), c.n_embd);
    assert_eq!((w.markov_w1.cols(), w.markov_w1.rows()), (c.markov_rank, c.n_vocab));
    assert_eq!((w.markov_w2.cols(), w.markov_w2.rows()), (c.markov_rank, c.n_vocab));
    assert_eq!(w.conf_proj.len(), c.n_embd + c.markov_rank);
    assert_eq!(w.layers.len(), c.n_layer);
    let q_dim = c.n_head * c.head_dim;
    let group_cols = q_dim / c.output_groups;
    let o_lora = c.output_groups * c.output_lora_rank;
    for layer in &w.layers {
        assert_eq!((layer.q_a.cols(), layer.q_a.rows()), (c.n_embd, c.q_lora_rank));
        assert_eq!((layer.q_b.cols(), layer.q_b.rows()), (c.q_lora_rank, q_dim));
        assert_eq!((layer.kv.cols(), layer.kv.rows()), (c.n_embd, c.head_dim));
        assert_eq!((layer.output_a.cols(), layer.output_a.rows()), (group_cols, o_lora));
        assert_eq!((layer.output_b.cols(), layer.output_b.rows()), (o_lora, c.n_embd));
        assert_eq!(layer.attn_sinks.len(), c.n_head);
        assert_eq!(layer.q_a_norm.len(), c.q_lora_rank);
        assert_eq!(layer.kv_a_norm.len(), c.head_dim);
        assert_eq!(layer.moe.router_bias.len(), c.experts.count);
        assert_eq!(layer.moe.gate_exps.n_expert(), c.experts.count);
        let expert = layer.moe.gate_exps.expert(0);
        assert_eq!((expert.cols(), expert.rows()), (c.n_embd, c.experts.ff));
    }

    // A file with fewer layers lacks the tensor the description names.
    let mut two = drafter.config.clone();
    two.n_layer = 2;
    two.clamp_exp.truncate(2);
    two.clamp_shexp.truncate(2);
    let two_gguf = open("two-layers", Synthetic { config: two, seed: 1 }.bytes());
    let err = Weights::load(&two_gguf, &c).expect_err("layer 2 is missing");
    assert!(
        matches!(&err, Error::File(FileError::MissingTensor { name })
            if name.starts_with("blk.2.")),
        "{err}"
    );

    // A description with another Markov rank refuses the tensors by shape.
    let mut wrong = c.clone();
    wrong.markov_rank += 1;
    let err = Weights::load(&gguf, &wrong).expect_err("the rank is wrong");
    assert!(
        matches!(&err, Error::File(FileError::TensorShape { name, .. })
            if name == "markov_w1.weight"),
        "{err}"
    );
}

struct Variant {
    name: &'static str,
    seed: u64,
    engram: bool,
    tweak: fn(&mut Config, &mut MainShape),
}

fn noop(_: &mut Config, _: &mut MainShape) {}

/// The review's variants d and d1 (one expert used) are left out of the golden:
/// llama.cpp's DSpark graph normalises a single pick (with a 6.1e-5 sum
/// clamp), while R's `Gate.forward` and this reference do not divide a single
/// pick; `a_single_pick_is_not_normalised` checks our choice.
fn variants() -> Vec<Variant> {
    vec![
        Variant { name: "a", seed: 1, engram: true, tweak: noop },
        Variant { name: "b", seed: 2, engram: false, tweak: noop },
        Variant {
            name: "c",
            seed: 3,
            engram: true,
            tweak: |c, m| {
                c.window = 5;
                m.sliding_window = 5;
                c.block = 7;
                c.target_layers = vec![3, 5, 7];
                let d = m.dspark.as_mut().unwrap();
                d.block_size = 7;
                d.target_layers = vec![3, 5, 7];
            },
        },
        Variant {
            name: "d2",
            seed: 4,
            engram: false,
            tweak: |c, _| {
                c.clamp_exp = vec![0.7, 0.5, 0.9];
                c.clamp_shexp = vec![10.0; 3];
            },
        },
        Variant {
            name: "d2s",
            seed: 4,
            engram: false,
            tweak: |c, _| {
                c.clamp_exp = vec![10.0; 3];
                c.clamp_shexp = vec![0.6, 0.8, 0.4];
            },
        },
        Variant {
            name: "d3",
            seed: 4,
            engram: false,
            tweak: |c, _| {
                c.rope_base = 500.0;
            },
        },
        Variant {
            name: "d4",
            seed: 4,
            engram: false,
            tweak: |c, _| {
                c.hc.sinkhorn_iterations = 7;
            },
        },
        Variant {
            name: "e",
            seed: 5,
            engram: true,
            tweak: |c, _| {
                c.n_layer = 2;
                c.clamp_exp.truncate(2);
                c.clamp_shexp.truncate(2);
                c.eps = 1e-20;
            },
        },
    ]
}

fn main_shape(engram: bool) -> MainShape {
    let mut shape = MainShape::tiny();
    if !engram {
        for layer in &mut shape.layers {
            let mut kind: Kind = *layer;
            kind.engram = false;
            *layer = kind;
        }
    }
    shape
}

struct GoldenWindow {
    p0: u32,
    anchor: u32,
    tokens: Vec<u32>,
    conf: Vec<f32>,
    logits: Vec<Vec<f32>>,
}

struct GoldenCase {
    name: String,
    layers: Vec<u32>,
    text: Vec<u32>,
    taps: Vec<Vec<f32>>,
    windows: Vec<GoldenWindow>,
}

fn parse_dspark_golden(text: &str) -> Vec<GoldenCase> {
    let mut cases: Vec<GoldenCase> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        match words[0] {
            "case" => cases.push(GoldenCase {
                name: words[1].to_owned(),
                layers: Vec::new(),
                text: Vec::new(),
                taps: Vec::new(),
                windows: Vec::new(),
            }),
            "layers" => {
                let case = cases.last_mut().expect("a case line comes first");
                case.layers = words[1..].iter().map(|w| w.parse().unwrap()).collect();
            }
            "text" => {
                let case = cases.last_mut().expect("a case line comes first");
                let n: usize = words[1].parse().unwrap();
                case.text = words[2..].iter().map(|w| w.parse().unwrap()).collect();
                assert_eq!(case.text.len(), n);
            }
            "tap" => {
                let case = cases.last_mut().expect("a case line comes first");
                let pos: usize = words[1].parse().unwrap();
                assert_eq!(pos, case.taps.len());
                case.taps.push(words[2..].iter().map(|w| w.parse().unwrap()).collect());
            }
            "window" => {
                let case = cases.last_mut().expect("a case line comes first");
                case.windows.push(GoldenWindow {
                    p0: words[1].parse().unwrap(),
                    anchor: words[2].parse().unwrap(),
                    tokens: Vec::new(),
                    conf: Vec::new(),
                    logits: Vec::new(),
                });
            }
            "tokens" => {
                let case = cases.last_mut().expect("a case line comes first");
                let w = case.windows.last_mut().expect("a window line comes first");
                w.tokens = words[1..].iter().map(|v| v.parse().unwrap()).collect();
            }
            "conf" => {
                let case = cases.last_mut().expect("a case line comes first");
                let w = case.windows.last_mut().expect("a window line comes first");
                w.conf = words[1..].iter().map(|v| v.parse().unwrap()).collect();
            }
            "logits" => {
                let case = cases.last_mut().expect("a case line comes first");
                let w = case.windows.last_mut().expect("a window line comes first");
                let row: usize = words[1].parse().unwrap();
                assert_eq!(row, w.logits.len());
                w.logits.push(words[2..].iter().map(|v| v.parse().unwrap()).collect());
            }
            other => panic!("unknown golden line word {other:?}: {line}"),
        }
    }
    cases
}

fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        err += d * d;
        norm += f64::from(w) * f64::from(w);
    }
    (err / norm.max(1e-300)).sqrt()
}

/// Worst logits relative RMS allowed with llama.cpp's own taps.
const BOUND_LLAMA_TAPS: f64 = 2e-6;
/// Worst logits relative RMS allowed with our main reference's taps.
const BOUND_OWN_TAPS: f64 = 5e-6;
/// Worst confidence difference allowed.
const BOUND_CONFIDENCE: f64 = 5e-6;

#[test]
fn the_dspark_drafter_matches_llama_cpp() {
    let golden = include_str!("golden/deepseek41-dspark.txt");
    let cases = parse_dspark_golden(golden);
    assert!(cases.len() >= 3, "the golden file has the draft windows");
    let mut worst_llama = 0.0f64;
    let mut worst_own = 0.0f64;
    let mut worst_conf = 0.0f64;
    let mut rows = 0usize;
    for case in &cases {
        let variant = variants()
            .into_iter()
            .find(|v| v.name == case.name)
            .unwrap_or_else(|| panic!("unknown variant {}", case.name));
        let mut shape = main_shape(variant.engram);
        let mut synthetic = Synthetic::tiny(variant.seed);
        (variant.tweak)(&mut synthetic.config, &mut shape);
        assert_eq!(synthetic.config.target_layers, case.layers);
        assert_eq!(synthetic.config.block, case.windows[0].tokens.len());
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let main_path = dir.join(format!("deepseek41-dspark-{}-main.gguf", case.name));
        let dft_path = dir.join(format!("deepseek41-dspark-{}-drafter.gguf", case.name));
        let scenario_path = dir.join(format!("deepseek41-dspark-{}-scenario.txt", case.name));
        MainSynthetic { shape: shape.clone(), seed: variant.seed }
            .write(&main_path)
            .expect("the test directory is writable");
        synthetic.write(&dft_path).expect("the test directory is writable");
        let scenario = format!(
            "L {}\nS {} {}\nW {} {}\n",
            case.layers.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
            case.text.len(),
            case.text.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
            case.windows.len(),
            case.windows.iter().map(|w| w.p0.to_string()).collect::<Vec<_>>().join(" "),
        );
        std::fs::write(&scenario_path, scenario).expect("the test directory is writable");

        let main_gguf = Gguf::open(&main_path).expect("the main model");
        let main = MainConfig::from_gguf(&main_gguf).expect("the main description");
        let mw = MainWeights::load(&main_gguf, &main).expect("the main weights");
        let dft_gguf = Gguf::open(&dft_path).expect("the drafter file");
        let c = Config::from_gguf(&dft_gguf).expect("the drafter description");
        let w = Weights::load(&dft_gguf, &c).expect("the drafter weights");
        let reference = Reference::new(&c, &w);
        let embed = |id: u32| {
            let mut row = vec![0.0f32; c.n_embd];
            mw.token_embd.decode_row(id as usize, &mut row);
            row
        };
        let head = |x: &[f32]| ares_model::reference::matmul(1, &mw.output, x, 1);

        let main_reference = MainReference::new(&main, &mw);
        let mut main_state = SequenceState::new(&main);
        let window = main_reference.forward(&mut main_state, &case.text, LogitRows::None);
        let layers: Vec<usize> = c.target_layers.iter().map(|&l| l as usize).collect();
        let our_taps = window.taps(&layers);
        assert_eq!(case.taps.len(), case.text.len());

        for (label, taps, bound) in
            [("llama taps", &case.taps, BOUND_LLAMA_TAPS), ("our taps", &our_taps, BOUND_OWN_TAPS)]
        {
            let mut state = State::new(&c);
            let mut injected = 0usize;
            let (mut case_worst, mut case_conf) = (0.0f64, 0.0f64);
            for golden_window in &case.windows {
                let p0 = golden_window.p0 as usize;
                if p0 > injected {
                    reference.seed(&mut state, injected as u32, &taps[injected..p0]);
                    injected = p0;
                }
                let got =
                    reference.draft(&state, golden_window.anchor, golden_window.p0, embed, head);
                assert_eq!(got.tokens, golden_window.tokens, "{} {label} window {p0}", case.name);
                assert_eq!(
                    got.ties,
                    DraftTies::default(),
                    "{} {label} window {p0} has a tie at a choice border",
                    case.name
                );
                for row in 0..c.block {
                    let max =
                        golden_window.logits[row].iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                    assert_eq!(
                        golden_window.logits[row].iter().filter(|&&v| v == max).count(),
                        1,
                        "{} window {p0} row {row} has a token tie in the golden",
                        case.name
                    );
                    let diff = relative_rms(&got.logits[row], &golden_window.logits[row]);
                    case_worst = case_worst.max(diff);
                    let conf = f64::from((got.confidence[row] - golden_window.conf[row]).abs());
                    case_conf = case_conf.max(conf);
                    rows += 1;
                }
            }
            eprintln!(
                "{} [{label}]: worst logits rel rms {case_worst:.3e}, worst conf {case_conf:.3e}",
                case.name
            );
            assert!(
                case_worst <= bound,
                "{} [{label}]: worst relative difference {case_worst:.3e} is above {bound:.1e}",
                case.name
            );
            assert!(
                case_conf <= BOUND_CONFIDENCE,
                "{} [{label}]: worst confidence difference {case_conf:.3e} is above {BOUND_CONFIDENCE:.1e}",
                case.name
            );
            if label == "llama taps" {
                worst_llama = worst_llama.max(case_worst);
            } else {
                worst_own = worst_own.max(case_worst);
            }
            worst_conf = worst_conf.max(case_conf);
        }
    }
    eprintln!(
        "all {rows} rows: worst llama taps {worst_llama:.3e}, worst our taps {worst_own:.3e}, worst confidence {worst_conf:.3e}"
    );
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = f64::from(g - w).abs();
        let limit = 3e-4 * f64::from(w.abs()).max(1.0);
        assert!(diff <= limit, "{what}[{i}]: {g} against {w}");
    }
}

fn plain_e4m3(x: f64) -> f64 {
    const MAX: f64 = 448.0;
    let x = x.clamp(-MAX, MAX);
    if x == 0.0 {
        return x;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    if a < 2f64.powi(-6) {
        let code = (a * 512.0).round_ties_even().clamp(0.0, 8.0);
        return sign * code * 2f64.powi(-9);
    }
    let mut exp = a.log2().floor() as i32;
    let mut mant = (a / 2f64.powi(exp) * 8.0).round_ties_even();
    if mant == 16.0 {
        exp += 1;
        mant = 8.0;
    }
    if exp > 8 {
        return sign * MAX;
    }
    if exp == 8 && mant > 14.0 {
        mant = 14.0;
    }
    sign * (mant / 8.0) * 2f64.powi(exp)
}

/// An independent plain E4M3 block rounding: groups of 32, one power-of-two
/// scale, `max|x|` at least `1e-4`.
fn plain_round8(values: &mut [f32]) {
    for group in values.chunks_mut(32) {
        let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(1e-4);
        let scale = 2f64.powf((amax / 448.0).log2().ceil());
        for v in group {
            let q = (f64::from(*v) / scale).clamp(-448.0, 448.0);
            *v = (plain_e4m3(q) * scale) as f32;
        }
    }
}

fn plain_matvec(w: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.cols(), x.len());
    let data = w.decode();
    let mut out = vec![0.0f32; w.rows()];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (i, &x) in x.iter().enumerate() {
            sum += f64::from(data[r * w.cols() + i]) * f64::from(x);
        }
        *o = sum as f32;
    }
    out
}

fn plain_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mean: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(eps)).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| (f64::from(v) * scale * f64::from(w)) as f32).collect()
}

fn plain_frequencies(dim: usize, base: f32) -> Vec<f32> {
    (0..dim / 2).map(|i| 1.0f32 / base.powf((2 * i) as f32 / dim as f32)).collect()
}

fn plain_rope(x: &mut [f32], freqs: &[f32], pos: usize, inverse: bool) {
    assert_eq!(x.len(), 2 * freqs.len());
    let pos = pos as f32;
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos * freq;
        let (sin, cos) = angle.sin_cos();
        let sin = if inverse { -sin } else { sin };
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = x0 * cos - x1 * sin;
        x[2 * i + 1] = x0 * sin + x1 * cos;
    }
}

fn plain_hc_mix(
    n: usize,
    hc: usize,
    rms_eps: f32,
    epsilon: f32,
    iterations: usize,
    mixer: &StreamMixer<'_>,
    h: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let wide = hc * n;
    let n_mix = hc * (2 + hc);
    let eps = f64::from(epsilon);
    let matrix = mixer.function.decode();
    let mean = h.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / wide as f64;
    let rsqrt = 1.0 / (mean + f64::from(rms_eps)).sqrt();
    let mut z = vec![0.0f64; n_mix];
    for r in 0..n_mix {
        let mut sum = 0.0f64;
        for (i, &x) in h.iter().enumerate() {
            sum += f64::from(matrix[r * wide + i]) * f64::from(x);
        }
        z[r] = sum * rsqrt;
    }
    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    for i in 0..hc {
        let raw = z[i] * f64::from(mixer.scale[0]) + f64::from(mixer.base[i]);
        pre[i] = (1.0 / (1.0 + (-raw).exp()) + eps) as f32;
        let raw = z[hc + i] * f64::from(mixer.scale[1]) + f64::from(mixer.base[hc + i]);
        post[i] = (2.0 / (1.0 + (-raw).exp())) as f32;
    }
    let mut comb = vec![0.0f64; hc * hc];
    for j in 0..hc {
        let mut row = Vec::with_capacity(hc);
        for k in 0..hc {
            let at = 2 * hc + j * hc + k;
            row.push(z[at] * f64::from(mixer.scale[2]) + f64::from(mixer.base[at]));
        }
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for k in 0..hc {
            comb[j * hc + k] = exps[k] / sum + eps;
        }
    }
    let norm_cols = |c: &mut [f64]| {
        for k in 0..hc {
            let sum: f64 = (0..hc).map(|j| c[j * hc + k]).sum::<f64>() + eps;
            for j in 0..hc {
                c[j * hc + k] /= sum;
            }
        }
    };
    let norm_rows = |c: &mut [f64]| {
        for j in 0..hc {
            let sum: f64 = (0..hc).map(|k| c[j * hc + k]).sum::<f64>() + eps;
            for k in 0..hc {
                c[j * hc + k] /= sum;
            }
        }
    };
    norm_cols(&mut comb);
    for _ in 1..iterations {
        norm_rows(&mut comb);
        norm_cols(&mut comb);
    }
    (pre, post, comb.into_iter().map(|v| v as f32).collect())
}

fn plain_hc_read(n: usize, hc: usize, h: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for (d, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for s in 0..hc {
            sum += f64::from(weight[s]) * f64::from(h[s * n + d]);
        }
        *o = sum as f32;
    }
    out
}

fn plain_hc_write(
    n: usize,
    hc: usize,
    h: &[f32],
    y: &[f32],
    post: &[f32],
    comb: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; hc * n];
    for t in 0..hc {
        for d in 0..n {
            let mut sum = f64::from(post[t]) * f64::from(y[d]);
            for s in 0..hc {
                sum += f64::from(comb[s * hc + t]) * f64::from(h[s * n + d]);
            }
            out[t * n + d] = sum as f32;
        }
    }
    out
}

fn plain_ffn(
    gate: &Matrix<'_>,
    up: &Matrix<'_>,
    down: &Matrix<'_>,
    x: &[f32],
    limit: f32,
    weight: f32,
    trained: bool,
) -> Vec<f32> {
    let mut input = x.to_vec();
    if trained {
        plain_round8(&mut input);
    }
    let g = plain_matvec(gate, &input);
    let u = plain_matvec(up, &input);
    let mut act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&g, &u)| {
            let g = if g > limit { limit } else { g };
            let u = u.clamp(-limit, limit);
            let silu = f64::from(g) / (1.0 + (-f64::from(g)).exp());
            (silu * f64::from(u)) as f32
        })
        .collect();
    for v in &mut act {
        *v *= weight;
    }
    if trained {
        plain_round8(&mut act);
    }
    plain_matvec(down, &act)
}

fn plain_moe(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
    trained: bool,
) -> (Vec<f32>, Vec<u32>) {
    let e = &config.experts;
    let logits = plain_matvec(&moe.router, x);
    let scores: Vec<f32> = logits
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            (if x > 34.0 { x } else { x.exp().ln_1p() }).sqrt() as f32
        })
        .collect();
    let biased = |id: usize| scores[id] + moe.router_bias[id];
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| biased(b).total_cmp(&biased(a)).then(a.cmp(&b)));
    let picked: Vec<usize> = order.into_iter().take(e.used).collect();
    let ids: Vec<u32> = picked.iter().map(|&id| id as u32).collect();
    let sum: f64 = picked.iter().map(|&id| f64::from(scores[id])).sum();
    let scale = f64::from(e.weights_scale);
    let weights: Vec<f32> = if e.used > 1 {
        picked.iter().map(|&id| (scale * f64::from(scores[id]) / (sum + 1e-20)) as f32).collect()
    } else {
        picked.iter().map(|&id| (scale * f64::from(scores[id])) as f32).collect()
    };
    let n = config.n_embd;
    let mut routed = vec![0.0f64; n];
    for (&id, &weight) in ids.iter().zip(&weights) {
        let ex = id as usize;
        let out = plain_ffn(
            &moe.gate_exps.expert(ex),
            &moe.up_exps.expert(ex),
            &moe.down_exps.expert(ex),
            x,
            config.clamp_exp[layer],
            weight,
            trained,
        );
        for (sum, &v) in routed.iter_mut().zip(&out) {
            *sum += f64::from(v);
        }
    }
    let shared = plain_ffn(
        &moe.shared_gate,
        &moe.shared_up,
        &moe.shared_down,
        x,
        config.clamp_shexp[layer],
        1.0,
        trained,
    );
    let output = routed.into_iter().zip(&shared).map(|(r, &s)| (r + f64::from(s)) as f32).collect();
    (output, ids)
}

fn plain_attention(
    config: &Config,
    weights: &Weights<'_>,
    state: &State,
    layer: usize,
    inputs: &[Vec<f32>],
    positions: &[u32],
    trained: bool,
) -> Vec<Vec<f32>> {
    let lw = &weights.layers[layer];
    let hd = config.head_dim;
    let rd = config.rope_dim;
    let q_dim = config.n_head * hd;
    let scale = 1.0 / (hd as f64).sqrt();
    let freqs = plain_frequencies(rd, config.rope_base);
    let mut queries = Vec::new();
    let mut block_kv = Vec::new();
    for (r, input) in inputs.iter().enumerate() {
        let mut input_in = input.clone();
        if trained {
            plain_round8(&mut input_in);
        }
        let qr = plain_norm(&plain_matvec(&lw.q_a, &input_in), &lw.q_a_norm, config.eps);
        let mut qr_in = qr.clone();
        if trained {
            plain_round8(&mut qr_in);
        }
        let mut q = plain_matvec(&lw.q_b, &qr_in);
        for h in 0..config.n_head {
            plain_rope(
                &mut q[h * hd + hd - rd..(h + 1) * hd],
                &freqs,
                positions[r] as usize,
                false,
            );
        }
        queries.push(q);
        let mut kv = plain_norm(&plain_matvec(&lw.kv, &input_in), &lw.kv_a_norm, config.eps);
        plain_rope(&mut kv[hd - rd..], &freqs, positions[r] as usize, false);
        if trained {
            plain_round8(&mut kv);
        }
        block_kv.push(kv);
    }
    let p0 = positions[0];
    let ring_positions: Vec<u32> = state
        .ring_positions(layer)
        .into_iter()
        .filter(|&pos| pos < p0 && u64::from(pos) + config.window as u64 >= u64::from(p0))
        .collect();
    let mut keys: Vec<Vec<f32>> = ring_positions
        .iter()
        .map(|&pos| state.ring(layer, pos).expect("the position is in the ring").to_vec())
        .collect();
    keys.extend(block_kv.iter().cloned());
    let mut outputs = Vec::new();
    for r in 0..inputs.len() {
        let mut heads = vec![0.0f32; q_dim];
        for h in 0..config.n_head {
            let qh = &queries[r][h * hd..(h + 1) * hd];
            let sink = f64::from(lw.attn_sinks[h]);
            let mut max = sink;
            let mut scores = Vec::with_capacity(keys.len());
            for key in &keys {
                let dot: f64 = qh.iter().zip(key).map(|(&q, &k)| f64::from(q) * f64::from(k)).sum();
                let score = dot * scale;
                scores.push(score);
                max = max.max(score);
            }
            let mut den = (sink - max).exp();
            let mut acc = vec![0.0f64; hd];
            for (key, &score) in keys.iter().zip(&scores) {
                let w = (score - max).exp();
                den += w;
                for (a, &k) in acc.iter_mut().zip(key) {
                    *a += w * f64::from(k);
                }
            }
            for d in 0..hd {
                heads[h * hd + d] = (acc[d] / den) as f32;
            }
            plain_rope(
                &mut heads[h * hd + hd - rd..(h + 1) * hd],
                &freqs,
                positions[r] as usize,
                true,
            );
        }
        if trained {
            plain_round8(&mut heads);
        }
        let group_cols = q_dim / config.output_groups;
        let oa = lw.output_a.decode();
        let mut joined = Vec::new();
        for g in 0..config.output_groups {
            let input = &heads[g * group_cols..(g + 1) * group_cols];
            for r in 0..config.output_lora_rank {
                let row = g * config.output_lora_rank + r;
                let mut sum = 0.0f64;
                for (i, &x) in input.iter().enumerate() {
                    sum += f64::from(oa[row * group_cols + i]) * f64::from(x);
                }
                joined.push(sum as f32);
            }
        }
        if trained {
            plain_round8(&mut joined);
        }
        outputs.push(plain_matvec(&lw.output_b, &joined));
    }
    outputs
}

fn plain_block(
    config: &Config,
    weights: &Weights<'_>,
    state: &State,
    ids: &[u32],
    p0: u32,
    embed: impl Fn(u32) -> Vec<f32>,
    trained: bool,
) -> (Vec<Vec<f32>>, Vec<Vec<Vec<u32>>>) {
    let n = config.n_embd;
    let hc = config.hc.count;
    let rows = ids.len();
    let mut h: Vec<Vec<f32>> = ids
        .iter()
        .map(|&id| {
            let row = embed(id);
            let mut streams = vec![0.0f32; hc * n];
            for s in 0..hc {
                streams[s * n..(s + 1) * n].copy_from_slice(&row);
            }
            streams
        })
        .collect();
    let mut pre: Vec<Vec<f32>> = (0..rows)
        .map(|_| {
            let mut p = vec![0.0f32; hc];
            p[0] = 1.0;
            p
        })
        .collect();
    let positions: Vec<u32> = (0..rows).map(|r| p0 + r as u32).collect();
    let mut routes = Vec::with_capacity(config.n_layer);
    for (layer, lw) in weights.layers.iter().enumerate() {
        let mut attn_pre = Vec::new();
        let mut attn_in = Vec::new();
        for r in 0..rows {
            let (pre_m, post_m, comb_m) = plain_hc_mix(
                n,
                hc,
                config.eps,
                config.hc.epsilon,
                config.hc.sinkhorn_iterations,
                &lw.hc_attn,
                &h[r],
            );
            let collapsed = plain_hc_read(n, hc, &h[r], &pre[r]);
            attn_in.push(plain_norm(&collapsed, &lw.attn_norm, config.eps));
            attn_pre.push((pre_m, post_m, comb_m));
        }
        let attn_out =
            plain_attention(config, weights, state, layer, &attn_in, &positions, trained);
        let mut after_attn = Vec::new();
        for r in 0..rows {
            after_attn.push(plain_hc_write(
                n,
                hc,
                &h[r],
                &attn_out[r],
                &attn_pre[r].1,
                &attn_pre[r].2,
            ));
        }
        let mut ffn_pre = Vec::new();
        let mut ffn_in = Vec::new();
        for r in 0..rows {
            let (pre_m, post_m, comb_m) = plain_hc_mix(
                n,
                hc,
                config.eps,
                config.hc.epsilon,
                config.hc.sinkhorn_iterations,
                &lw.hc_ffn,
                &after_attn[r],
            );
            let collapsed = plain_hc_read(n, hc, &after_attn[r], &attn_pre[r].0);
            ffn_in.push(plain_norm(&collapsed, &lw.ffn_norm, config.eps));
            ffn_pre.push((pre_m, post_m, comb_m));
        }
        let mut layer_routes = Vec::new();
        let mut next_h = Vec::new();
        for r in 0..rows {
            let (moe_out, picked) = plain_moe(config, layer, &lw.moe, &ffn_in[r], trained);
            layer_routes.push(picked);
            next_h.push(plain_hc_write(
                n,
                hc,
                &after_attn[r],
                &moe_out,
                &ffn_pre[r].1,
                &ffn_pre[r].2,
            ));
        }
        routes.push(layer_routes);
        h = next_h;
        pre = ffn_pre.iter().map(|(pre_m, _, _)| pre_m.clone()).collect();
    }
    let hidden = (0..rows).map(|r| plain_hc_read(n, hc, &h[r], &pre[r])).collect();
    (hidden, routes)
}

#[test]
fn the_seed_matches_a_plain_calculation() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("seed-drafter", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let width = config.target_layers.len() * config.n_embd;
    let tap: Vec<f32> = (0..width).map(|i| (((i * 13) % 37) as f32 - 18.0) * 0.03).collect();
    let pos = 5u32;
    let freqs = plain_frequencies(config.rope_dim, config.rope_base);
    for (rounding, trained, ring_round) in [
        (Rounding::Plain, false, false),
        (Rounding::Packed, false, true),
        (Rounding::AsTrained, true, true),
    ] {
        let reference = Reference::new(&config, &weights).rounding(rounding);
        let mut state = State::new(&config);
        reference.seed(&mut state, pos, std::slice::from_ref(&tap));
        assert_eq!(state.ring_positions(0), vec![pos]);
        let mut tap_in = tap.clone();
        if trained {
            plain_round8(&mut tap_in);
        }
        let mut main_in =
            plain_norm(&plain_matvec(&weights.fc, &tap_in), &weights.enc_output_norm, config.eps);
        if trained {
            plain_round8(&mut main_in);
        }
        for (layer, lw) in weights.layers.iter().enumerate() {
            let mut want = plain_norm(&plain_matvec(&lw.kv, &main_in), &lw.kv_a_norm, config.eps);
            plain_rope(&mut want[config.head_dim - config.rope_dim..], &freqs, pos as usize, false);
            if ring_round {
                plain_round8(&mut want);
            }
            let got = state.ring(layer, pos).expect("the seeded ring cell");
            close(got, &want, &format!("ring {rounding:?} layer {layer}"));
        }
    }
}

#[test]
fn the_seed_refuses_rows_that_do_not_follow_the_last_cell() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("seed-guard", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let reference = Reference::new(&config, &weights);
    let width = config.target_layers.len() * config.n_embd;
    let tap: Vec<f32> = (0..width).map(|i| (i as f32 - 10.0) * 0.01).collect();
    let mut state = State::new(&config);
    reference.seed(&mut state, 0, std::slice::from_ref(&tap));
    assert_eq!(state.last_position(), Some(0));
    reference.seed(&mut state, 1, std::slice::from_ref(&tap));
    assert_eq!(state.last_position(), Some(1));
    for bad in [3u32, 1, 0] {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            reference.seed(&mut state, bad, std::slice::from_ref(&tap));
        }))
        .expect_err("a row that does not follow the last cell must be refused");
        let text = if let Some(s) = caught.downcast_ref::<String>() {
            s.clone()
        } else if let Some(s) = caught.downcast_ref::<&str>() {
            (*s).to_owned()
        } else {
            String::new()
        };
        assert!(text.contains("does not follow"), "{text}");
        assert_eq!(state.last_position(), Some(1));
    }
    // A window without an accepted row changes nothing, and several rows end at their last one.
    let before = state.clone();
    reference.seed(&mut state, 2, &[]);
    assert_eq!(state, before);
    reference.seed(&mut state, 2, &[tap.clone(), tap.clone(), tap.clone()]);
    assert_eq!(state.last_position(), Some(4));
}

#[test]
fn the_taps_come_from_the_main_window_at_an_engram_layer() {
    let main_gguf = open("taps-main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main description");
    let main_weights = MainWeights::load(&main_gguf, &main).expect("the main weights");
    let text = vec![5u32, 7, 11, 3, 9, 12];
    let reference = MainReference::new(&main, &main_weights);
    let mut state = SequenceState::new(&main);
    let window = reference.forward(&mut state, &text, LogitRows::None);
    assert!(main.layers[1].engram, "the made-up model has Engram at layer 1");
    let taps = window.taps(&[1]);
    assert_eq!(taps.len(), text.len());
    let rows: Vec<EngramToken> = text.iter().map(|&id| EngramToken { id, image: false }).collect();
    let hc = main.hyper_connection.count;
    let n = main.n_embd;
    for pos in 0..text.len() {
        let h = window.residual_row(0, pos).expect("the residual after layer 0");
        let after =
            engram_layer(&main, &main_weights, 1, pos, &rows[..=pos], h, Rounding::Plain).output;
        let mut want = Vec::with_capacity(n);
        for d in 0..n {
            let mut sum = 0.0f64;
            for stream in 0..hc {
                sum += f64::from(after[stream * n + d]);
            }
            want.push((sum / hc as f64) as f32);
        }
        close(&taps[pos], &want, &format!("layer 1 tap {pos}"));
    }
}

fn embed_row(main_weights: &MainWeights<'_>, n: usize, id: u32) -> Vec<f32> {
    let mut row = vec![0.0f32; n];
    main_weights.token_embd.decode_row(id as usize, &mut row);
    row
}

type PlainDraft = (Vec<u32>, Vec<Vec<f32>>, Vec<f32>, Vec<Vec<f32>>, Vec<Vec<Vec<u32>>>);

fn plain_draft(
    config: &Config,
    weights: &Weights<'_>,
    state: &State,
    main_weights: &MainWeights<'_>,
    anchor: u32,
    p0: u32,
    trained: bool,
) -> PlainDraft {
    let embed = |id: u32| embed_row(main_weights, config.n_embd, id);
    let mut ids = vec![anchor];
    ids.extend(std::iter::repeat_n(config.noise_token, config.block - 1));
    let (hidden, routes) = plain_block(config, weights, state, &ids, p0, embed, trained);
    let mut tokens = Vec::new();
    let mut logits = Vec::new();
    let mut confidence = Vec::new();
    let mut prev = anchor;
    for row_hidden in &hidden {
        let normed = plain_norm(row_hidden, &weights.output_norm, config.eps);
        let mut row = plain_matvec(&main_weights.output, &normed);
        let mut e = vec![0.0f32; config.markov_rank];
        weights.markov_w1.decode_row(prev as usize, &mut e);
        let bias = plain_matvec(&weights.markov_w2, &e);
        for (out, &b) in row.iter_mut().zip(&bias) {
            *out += b;
        }
        let mut best = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        for (id, &v) in row.iter().enumerate() {
            if v > best_value {
                best_value = v;
                best = id;
            }
        }
        tokens.push(best as u32);
        logits.push(row);
        let mut logit = 0.0f64;
        for (d, &v) in row_hidden.iter().enumerate() {
            logit += f64::from(v) * f64::from(weights.conf_proj[d]);
        }
        for (d, &v) in e.iter().enumerate() {
            logit += f64::from(v) * f64::from(weights.conf_proj[config.n_embd + d]);
        }
        confidence.push((1.0 / (1.0 + (-logit).exp())) as f32);
        prev = best as u32;
    }
    (tokens, logits, confidence, hidden, routes)
}

#[test]
fn the_heads_match_a_plain_calculation() {
    let main_gguf = open("heads-main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main description");
    let main_weights = MainWeights::load(&main_gguf, &main).expect("the main weights");
    let drafter = Synthetic::tiny(1);
    let gguf = open("heads-drafter", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let width = config.target_layers.len() * config.n_embd;
    let taps: Vec<Vec<f32>> = (0..15)
        .map(|p| (0..width).map(|i| (((p * 7 + i * 11) % 41) as f32 - 20.0) * 0.02).collect())
        .collect();
    let anchor = 5u32;
    let p0 = 15u32;
    let embed = |id: u32| embed_row(&main_weights, config.n_embd, id);
    let head = |x: &[f32]| plain_matvec(&main_weights.output, x);
    let mut plain_hidden = None;
    for (rounding, trained) in [(Rounding::Plain, false), (Rounding::AsTrained, true)] {
        let reference = Reference::new(&config, &weights).rounding(rounding);
        let mut state = State::new(&config);
        reference.seed(&mut state, 0, &taps);
        let got = reference.draft(&state, anchor, p0, embed, head);
        let (want_tokens, want_logits, want_confidence, want_hidden, want_routes) =
            plain_draft(&config, &weights, &state, &main_weights, anchor, p0, trained);
        assert_eq!(got.tokens, want_tokens, "{rounding:?}");
        assert_eq!(got.routes, want_routes, "{rounding:?}");
        assert_eq!(got.logits.len(), config.block);
        assert_eq!(got.confidence.len(), config.block);
        for r in 0..config.block {
            close(&got.hidden[r], &want_hidden[r], &format!("{rounding:?} hidden {r}"));
            close(&got.logits[r], &want_logits[r], &format!("{rounding:?} logits {r}"));
            assert!(
                (got.confidence[r] - want_confidence[r]).abs() < 1e-5,
                "{rounding:?} confidence {r}"
            );
            assert!(got.confidence[r] > 0.0 && got.confidence[r] < 1.0, "confidence {r}");
            assert!((got.tokens[r] as usize) < config.n_vocab);
        }
        if let Some(plain) = &plain_hidden {
            assert_ne!(&got.hidden, plain, "the as-trained option rounds something");
        } else {
            plain_hidden = Some(got.hidden.clone());
        }
    }
}

#[test]
fn equal_scores_pick_the_lower_ids_and_report_ties() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("pick-ties", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let mut c = config.clone();
    c.experts.used = 2;
    let n = c.experts.count;
    let bias = vec![0.0f32; n];
    let mut scores = vec![0.0f32; n];
    scores[0] = 5.0;
    scores[1] = 2.0;
    scores[2] = 2.0;
    let (ids, weights, tie) = pick_experts(&c, &scores, &bias);
    assert_eq!(&ids[..2], &[0, 1]);
    assert!(tie);
    let scale = f64::from(c.experts.weights_scale);
    let sum = 7.0;
    for (id, &w) in ids.iter().zip(&weights) {
        let want = (scale * f64::from(scores[*id as usize]) / (sum + 1e-20)) as f32;
        assert!((w - want).abs() < 1e-6, "{w} against {want}");
    }
    let mut scores2 = vec![0.0f32; n];
    scores2[0] = 5.0;
    scores2[1] = 3.0;
    scores2[2] = 2.0;
    let (ids, _, tie) = pick_experts(&c, &scores2, &bias);
    assert_eq!(&ids[..2], &[0, 1]);
    assert!(!tie);
    let all = vec![0.5f32; n];
    let (ids, _, tie) = pick_experts(&c, &all, &bias);
    assert_eq!(&ids[..2], &[0, 1]);
    assert!(tie);
    assert_eq!(pick_token(&[1.0, 2.0, 2.0, 0.5]), (1, true));
    assert_eq!(pick_token(&[1.0, 3.0, 2.0]), (1, false));
    assert_eq!(pick_token(&[2.0, 2.0, 2.0]), (0, true));
}

#[test]
fn a_single_pick_is_not_normalised() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("single-pick", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let mut c = config.clone();
    c.experts.used = 1;
    let n = c.experts.count;
    let mut scores = vec![0.25f32; n];
    scores[3] = 0.8;
    let bias = vec![0.0f32; n];
    let (ids, weights, tie) = pick_experts(&c, &scores, &bias);
    assert_eq!(ids, vec![3]);
    let want = (f64::from(c.experts.weights_scale) * 0.8) as f32;
    assert_eq!(weights, vec![want]);
    assert!(!tie);
    // llama.cpp's DSpark graph normalises a single pick (src/models/dspark.cpp:802);
    // R's Gate.forward and this reference do not. Variants d and d1 are therefore not in the golden.
}

#[test]
fn the_block_matches_a_plain_calculation() {
    let main_gguf = open("block-main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main description");
    let main_weights = MainWeights::load(&main_gguf, &main).expect("the main weights");
    let drafter = Synthetic::tiny(1);
    let gguf = open("block-drafter", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let width = config.target_layers.len() * config.n_embd;
    let taps: Vec<Vec<f32>> = (0..16)
        .map(|p| (0..width).map(|i| (((p * 7 + i * 11) % 41) as f32 - 20.0) * 0.02).collect())
        .collect();
    let mut ids = vec![config.noise_token; config.block];
    ids[0] = 5;
    let p0 = 15u32;
    let embed = |id: u32| embed_row(&main_weights, config.n_embd, id);
    let mut plain_hidden = None;
    for (rounding, trained) in [(Rounding::Plain, false), (Rounding::AsTrained, true)] {
        let reference = Reference::new(&config, &weights).rounding(rounding);
        let mut state = State::new(&config);
        reference.seed(&mut state, 0, &taps);
        let got = reference.block(&state, &ids, p0, embed);
        let (want_hidden, want_routes) =
            plain_block(&config, &weights, &state, &ids, p0, embed, trained);
        assert_eq!(got.routes, want_routes, "{rounding:?}");
        assert_eq!(got.hidden.len(), config.block);
        for (r, (g, w)) in got.hidden.iter().zip(&want_hidden).enumerate() {
            close(g, w, &format!("{rounding:?} block hidden row {r}"));
        }
        if let Some(plain) = &plain_hidden {
            assert_ne!(&got.hidden, plain, "the as-trained option rounds something");
        } else {
            plain_hidden = Some(got.hidden.clone());
        }
    }
}
