//! LoRA adapters against merged weights on the Qwen4 dense pipeline (stream mixers among the
//! targets) and on a mixture: the same model with the adapter's delta added to the weights is
//! the reference the runtime's logits are compared with.
//!
//! Needs `ARES_TEST_CUDA=1` or `ARES_TEST_VULKAN=1`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ares_core::GgmlType;
use ares_cuda::Precision;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::dense::{
    Dense, Options as DenseOptions, Rows as DenseRows, Scoring, Session as DenseSession, Spread,
    Wanted as DenseWanted,
};
use ares_model::lora::{LoraSet, PairKind};
use ares_model::mixture::{
    InRam, ModelOptions, Options as MixOptions, Rows as MixRows, Session as MixSession,
    SessionOptions, Spread as MixSpread, Wanted as MixWanted,
};
use ares_model::pipeline::FeedForwardTensors;
use ares_model::qwen4exp::synthetic::{Shape, Synthetic, Types};
use ares_model::qwen4exp::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_model::synthetic::made_up;
use ares_model::synthetic::nemochonk::{
    Holds as NanoHolds, Second, Shape as NanoShape, Synthetic as Nano, Types as NanoTypes,
};
use common::gpu::TestDevice;
use common::helpers::{is_near_best, rel_max};
use common::model::byte_tokenizer;

/// The scale at which [`write_adapter`]'s pairs change a model's logits as much as the logits
/// themselves.
const STRONG: f32 = 20.0;

fn fill(seed: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| ((((seed + i) * 7) % 11) as f32 - 5.0) * 0.01).collect()
}

/// Writes an adapter for the tensors of `base` that exist, as a rank-2 pair.
fn write_adapter(base: &Gguf, arch: &str, targets: &[&str], path: &Path) {
    let rank = 2usize;
    let mut adapter = GgufBuilder::new()
        .str("general.type", "adapter")
        .str("general.architecture", arch)
        .str("adapter.type", "lora");
    let mut seed = 1usize;
    for name in targets {
        let Some(tensor) = base.tensor(name) else { continue };
        let dims = tensor.dims.as_slice();
        assert_eq!(dims.len(), 2, "{name}");
        if *name == "token_embd.weight" {
            // llama.cpp's flipped embedding pair.
            adapter = adapter
                .tensor_f32(
                    "token_embd.weight.lora_a",
                    &[rank as u64, dims[1]],
                    &fill(seed, rank * dims[1] as usize),
                )
                .tensor_f32(
                    "token_embd.weight.lora_b",
                    &[rank as u64, dims[0]],
                    &fill(seed + 2, rank * dims[0] as usize),
                );
        } else {
            let (n_in, n_out) = (dims[0] as usize, dims[1] as usize);
            adapter = adapter
                .tensor_f32(
                    &format!("{name}.lora_a"),
                    &[dims[0], rank as u64],
                    &fill(seed, n_in * rank),
                )
                .tensor_f32(
                    &format!("{name}.lora_b"),
                    &[rank as u64, dims[1]],
                    &fill(seed + 2, n_out * rank),
                );
        }
        seed += 5;
    }
    std::fs::write(path, adapter.build()).expect("write adapter");
}

/// The base file with every adapter pair merged into its weights, all in f32.
fn merged_gguf(base: &Gguf, set: &LoraSet, scales: &[f32], path: &Path) {
    let mut builder = GgufBuilder::new();
    for (key, ty, bytes) in base.raw_metadata() {
        builder = builder.raw(key, ty, bytes);
    }
    for tensor in base.tensors() {
        let dims = tensor.dims.as_slice();
        let n = tensor.dims.n_values().unwrap() as usize;
        let mut values = vec![0.0f32; n];
        ares_quant::dequantize(tensor.ty, base.data(tensor), &mut values).unwrap();
        if dims.len() == 2 {
            let (cols, rows) = (dims[0] as usize, dims[1] as usize);
            for (adapter, &factor) in set.adapters.iter().zip(scales) {
                let Some(pair) = adapter.pairs.get(&tensor.name) else { continue };
                let rank = pair.rank as usize;
                match pair.kind {
                    PairKind::Matrix => {
                        assert_eq!((pair.n_in as usize, pair.n_out as usize), (cols, rows));
                        for r in 0..rows {
                            for c in 0..cols {
                                let mut sum = 0.0f32;
                                for k in 0..rank {
                                    sum += pair.b[r * rank + k] * pair.a[k * cols + c];
                                }
                                values[r * cols + c] += factor * sum;
                            }
                        }
                    }
                    PairKind::Embedding => {
                        let (n_embd, vocab) = (pair.n_in as usize, pair.n_out as usize);
                        assert_eq!((n_embd, vocab), (cols, rows));
                        for token in 0..vocab {
                            for j in 0..n_embd {
                                let mut sum = 0.0f32;
                                for k in 0..rank {
                                    sum += pair.b[j * rank + k] * pair.a[token * rank + k];
                                }
                                values[token * n_embd + j] += factor * sum;
                            }
                        }
                    }
                }
            }
        }
        builder = builder.tensor_f32(&tensor.name, dims, &values);
    }
    std::fs::write(path, builder.build()).expect("write merged");
}

fn temp_dir(tag: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("lora-ref-{tag}"));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (f64::from(*g), f64::from(*w));
        num += (g - w) * (g - w);
        den += w * w;
    }
    (num / den.max(1e-30)).sqrt()
}

fn check_logits(label: &str, got: &[f32], want: &[f32], worst: &mut f64) {
    assert_eq!(got.len(), want.len(), "{label}");
    let err = rel_max(got, want);
    let rms = rel_rms(got, want);
    *worst = worst.max(rms);
    assert!(err < 2e-2, "{label}: relative max {err:.3e}");
    let pick =
        got.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(t, _)| t as u32);
    let expected =
        want.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(t, _)| t as u32);
    assert!(
        pick == expected || is_near_best(pick, want, err),
        "{label}: pick {pick}, reference {expected}"
    );
}

/// Dense Qwen4 with an adapter on its recurrent output, attention output, dense feed-forward
/// down, stream mixers, head and embedding: the scored logits of a prompt and of decode rows
/// match the same model with the deltas merged into its weights.
#[test]
fn dense_qwen4_lora_matches_its_merged_weights_with_stream_mixers() {
    if common::gpu::enabled() {
        dense_qwen4_lora_on::<ares_cuda::Device>();
    }
    if common::gpu::vulkan_enabled() {
        dense_qwen4_lora_on::<ares_vulkan::Device>();
    }
}

fn dense_qwen4_lora_on<D: TestDevice>() {
    let dir = temp_dir("dense-qwen4");
    let synthetic = Synthetic {
        shape: Shape::small_dense_kernels(),
        seed: 7,
        types: Types::F32,
        lazy_type: None,
    };
    let base_path = dir.join("base.gguf");
    std::fs::write(&base_path, synthetic.bytes()).unwrap();
    let base = Gguf::open(&base_path).unwrap();
    let targets = [
        "blk.0.ssm_out.weight",
        "blk.3.attn_output.weight",
        "blk.0.ffn_down.weight",
        "blk.0.hc_attn_down.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_ffn_down.weight",
        "blk.0.hc_ffn_up.weight",
        "output.weight",
        "token_embd.weight",
    ];
    let adapter_path = dir.join("adapter.gguf");
    write_adapter(&base, "qwen4exp", &targets, &adapter_path);
    let set = Arc::new(LoraSet::load(&base, &[(adapter_path, 1.0)]).unwrap());
    let merged_path = dir.join("merged.gguf");
    merged_gguf(&base, &set, &[1.0], &merged_path);
    let merged_gguf = Gguf::open(&merged_path).unwrap();
    let config = Config::from_gguf(&merged_gguf).unwrap();
    let weights = Weights::load(&merged_gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights);

    let prompt: Vec<u32> = (0..20).map(|i| (i * 7 + 3) as u32 % config.n_vocab as u32).collect();
    let two = D::count() >= 2;
    let mut placements: Vec<(&str, Spread, Vec<u32>)> = vec![("single", Spread::Single, vec![0])];
    if two && D::TENSOR_SPLIT {
        placements.push(("tensor", Spread::Tensor(vec![0.5, 0.5]), vec![0, 1]));
    }
    if two {
        placements.push(("layer", Spread::Layer(vec![0.5, 0.5]), vec![0, 1]));
    }
    for (placement, spread, ordinals) in &placements {
        let options = DenseOptions {
            precision: Precision::Exact,
            lora: Some(set.clone()),
            max_rows: 32,
            logit_rows: 32,
            window_rows: 8,
            pool_pages: 2,
            ..DenseOptions::default()
        };
        let model = Arc::new(
            Dense::new(
                Gguf::open(&base_path).unwrap(),
                byte_tokenizer(None),
                "q4",
                spread,
                options,
                256,
            )
            .unwrap(),
        );
        let devices: Vec<D> = ordinals.iter().map(|d| D::open(*d)).collect();
        let mut session = DenseSession::start(model, devices, 1, 256, 256 << 20).unwrap();
        let mut state = SequenceState::new(&config);
        let mut want: Vec<Vec<f32>> = {
            let window = reference.window(&state, &prompt, LogitRows::All).unwrap();
            reference.commit(&mut state, &window, prompt.len()).unwrap();
            (0..prompt.len()).map(|r| window.logits_of(r).unwrap().to_vec()).collect()
        };
        let mut worst = 0.0f64;
        let scores: Vec<(u32, u32)> = (0..prompt.len() as u32)
            .flat_map(|r| (0..config.n_vocab as u32).map(move |t| (r, t)))
            .collect();
        let out = session
            .step_scored(
                &[DenseRows {
                    slot: 0,
                    position: 0,
                    tokens: &prompt,
                    direct: true,
                    wanted: DenseWanted::All,
                }],
                Scoring { top: 0, scores: &scores },
            )
            .unwrap();
        let got: Vec<Vec<f32>> =
            out.scores.chunks_exact(config.n_vocab).map(|r| r.to_vec()).collect();
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            check_logits(&format!("{placement}, prompt row {r}"), g, w, &mut worst);
        }
        // Two decode rows.
        for step in 0..2 {
            let last = want.last().unwrap();
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(t, _)| t as u32);
            let token = [next];
            let window = reference.window(&state, &token, LogitRows::Last).unwrap();
            let next_want = window.logits_of(0).unwrap().to_vec();
            reference.commit(&mut state, &window, 1).unwrap();
            want.push(next_want.clone());
            let scores: Vec<(u32, u32)> = (0..config.n_vocab as u32).map(|t| (0, t)).collect();
            let out = session
                .step_scored(
                    &[DenseRows {
                        slot: 0,
                        position: (prompt.len() + step) as u32,
                        tokens: &token,
                        direct: true,
                        wanted: DenseWanted::Last,
                    }],
                    Scoring { top: 0, scores: &scores },
                )
                .unwrap();
            check_logits(
                &format!("{placement}, decode {step}"),
                out.scores,
                &next_want,
                &mut worst,
            );
        }
        eprintln!("RES dense Qwen4 LoRA {placement}: logits within {worst:.2e} rel RMS");
    }
}

/// A mixture with an adapter on its recurrent output, attention output, shared experts,
/// stream mixers, head and embedding: the logits of a prompt and a decode row match the same
/// model with the deltas merged into its weights.
#[test]
fn mixture_lora_matches_its_merged_weights() {
    mixture_lora(false, Precision::Exact);
}

/// The same on a file that stores the recurrent in-projections and the mixers' down and
/// inject matrices as merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`),
/// as the real model files do: an adapter's pair on a merged tensor covers both halves, and
/// each half takes its own rows of it (finding 1 of the review of #443).
#[test]
fn mixture_lora_on_merged_tensors_matches_its_merged_weights() {
    mixture_lora(true, Precision::Exact);
}

/// The merged-tensor model again with the default fast precision of the kernels.
#[test]
fn mixture_lora_on_merged_tensors_matches_its_merged_weights_in_fast_precision() {
    mixture_lora(true, Precision::Fast);
}

fn mixture_lora(merged_tensors: bool, precision: Precision) {
    if !common::gpu::enabled() {
        eprintln!("skipped on CUDA: set ARES_TEST_CUDA=1");
        return;
    }
    let dir = temp_dir("mixture");
    let shape = Shape {
        n_embd: 256,
        mixer_rank: 32,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 128,
        rope_dim: 64,
        rope_sections: [11, 11, 10, 0],
        indexer_heads: 3,
        indexer_dim: 128,
        n_k_heads: 2,
        n_v_heads: 4,
        state_size: 128,
        n_expert: 16,
        n_expert_used: 2,
        expert_ff: 64,
        shared_ff: 64,
        ngram: None,
        ..Shape::small()
    };
    let synthetic = Synthetic { shape, seed: 13, types: Types::F32, lazy_type: None };
    let base_path = dir.join("base.gguf");
    let bytes =
        if merged_tensors { synthetic.bytes_merged(None, false) } else { synthetic.bytes() };
    std::fs::write(&base_path, bytes).unwrap();
    let base = Gguf::open(&base_path).unwrap();
    let mut targets = vec![
        "blk.0.ssm_out.weight",
        "blk.3.attn_output.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_ffn_up.weight",
        "output.weight",
        "token_embd.weight",
    ];
    if merged_tensors {
        targets.extend([
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_beta_alpha.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_ffn_down_inject.weight",
            "blk.1.attn_qkv_gate.weight",
        ]);
    } else {
        targets.extend(["blk.0.hc_attn_down.weight", "blk.0.hc_ffn_down.weight"]);
    }
    let adapter_path = dir.join("adapter.gguf");
    write_adapter(&base, "qwen4exp", &targets, &adapter_path);
    let set = Arc::new(LoraSet::load(&base, &[(adapter_path, 1.0)]).unwrap());
    let merged_path = dir.join("merged.gguf");
    merged_gguf(&base, &set, &[1.0], &merged_path);
    let merged_gguf = Gguf::open(&merged_path).unwrap();

    let prompt: Vec<u32> = (0..8).map(|i| (i * 5 + 1) as u32 % 128).collect();
    let run = |gguf: &Gguf, lora: Option<Arc<LoraSet>>| -> Vec<Vec<f32>> {
        let config = Config::from_gguf(gguf).unwrap();
        let (shape, tensors) = common::described(gguf);
        let opts = ModelOptions {
            part: MixOptions {
                precision,
                max_rows: 8,
                logit_rows: 8,
                window_rows: 0,
                max_slots: 1,
                cells: 256,
                pool_pages: 0,
                lora,
                ..MixOptions::default()
            },
            spread: MixSpread::Layers,
            reserve: Some(0),
            cpu_workers: Some(2),
            ..ModelOptions::default()
        };
        let session_opts =
            SessionOptions { model: opts, ram_tier: Some(64 << 20), ..SessionOptions::default() };
        let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
        let mut session =
            MixSession::open(gguf, &shape, &tensors, vec![device], session_opts).unwrap();
        let n_expert = config.experts().count as u32;
        session.fill(&mut |_| (0..n_expert).collect()).unwrap();
        let _ = session
            .step(&[MixRows { slot: 0, tokens: &prompt, direct: true, wanted: MixWanted::All }])
            .unwrap();
        let mut logits: Vec<Vec<f32>> =
            (0..prompt.len()).map(|r| session.logits(r).unwrap().to_vec()).collect();
        let next = logits
            .last()
            .unwrap()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(t, _)| t as u32);
        let token = [next];
        let _ = session
            .step(&[MixRows { slot: 0, tokens: &token, direct: true, wanted: MixWanted::Last }])
            .unwrap();
        logits.push(session.logits(0).unwrap().to_vec());
        logits
    };
    let want = run(&merged_gguf, None);
    let got = run(&base, Some(set));
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (r, (g, w)) in got.iter().zip(&want).enumerate() {
        let label = if r < prompt.len() {
            format!("mixture prompt row {r}")
        } else {
            "mixture decode".to_owned()
        };
        check_logits(&label, g, w, &mut worst);
    }
    eprintln!(
        "RES mixture LoRA (merged tensors {merged_tensors}, {precision:?}): logits within \
         {worst:.2e} rel RMS of merged weights"
    );
}

/// A strong adapter on the projections around narrow experts (`latent.up`) in wide steps, whose
/// quantized dense types take f16 rows under exact precision: the delta of `latent.up` reads
/// the rows the norm wrote, not what the shared expert left in the scratch, and matches the
/// merged weights.
#[test]
fn mixture_lora_on_narrow_experts_wide_steps_matches_its_merged_weights() {
    if !common::gpu::enabled() {
        eprintln!("skipped on CUDA: set ARES_TEST_CUDA=1");
        return;
    }
    let dir = temp_dir("mixture-latent-up");
    let mut case = made_up("qwen4exp")
        .into_iter()
        .find(|case| case.name.contains("narrow experts"))
        .expect("the made-up model narrowing its experts");
    let mut synthetic = Synthetic::small_kernels(13);
    (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (128, 128);
    synthetic.shape.n_expert = 96;
    synthetic.types = Types::Weights(GgmlType::Q8_0);
    case.file = synthetic.bytes_with_experts(GgmlType::Q8_0, GgmlType::Q8_0);
    let base_path = dir.join("base.gguf");
    std::fs::write(&base_path, &case.file).unwrap();
    let base = Gguf::open(&base_path).unwrap();
    let (shape, _) = case.describe(&base);
    let targets: Vec<String> = shape
        .moe_layers(0..shape.n_layer())
        .map(|layer| format!("blk.{layer}.ffn_down_shexp.weight"))
        .collect();
    let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
    assert_eq!(targets.len(), 4, "{targets:?}");
    assert!(targets.iter().all(|name| base.tensor(name).is_some()), "{targets:?}");
    let adapter_path = dir.join("adapter.gguf");
    write_adapter(&base, "qwen4exp", &targets, &adapter_path);
    let set = Arc::new(LoraSet::load(&base, &[(adapter_path, STRONG)]).unwrap());
    let merged_path = dir.join("merged.gguf");
    merged_gguf(&base, &set, &[STRONG], &merged_path);
    let merged = Gguf::open(&merged_path).unwrap();

    let steps = [40usize, 24, 9, 12];
    let vocab = shape.n_vocab as u32;
    let prompt: Vec<u32> =
        (0..steps.iter().sum::<usize>() as u32).map(|i| (i * 5 + 1) % vocab).collect();
    let run = |gguf: &Gguf, lora: Option<Arc<LoraSet>>| -> Vec<Vec<f32>> {
        let config = Config::from_gguf(gguf).unwrap();
        let (shape, mut tensors) = case.describe(gguf);
        for layer in &mut tensors.layers {
            if let FeedForwardTensors::Experts(moe) = &mut layer.ffn {
                moe.latent.as_mut().expect("narrow experts").up = moe.shared.ffn.down;
            }
        }
        let opts = ModelOptions {
            part: MixOptions {
                precision: Precision::Exact,
                max_rows: 64,
                logit_rows: 8,
                window_rows: 0,
                max_slots: 1,
                cells: 512,
                pool_pages: 0,
                lora,
                ..MixOptions::default()
            },
            spread: MixSpread::Layers,
            in_ram: InRam::Never,
            reserve: Some(0),
            cpu_workers: Some(2),
            ..ModelOptions::default()
        };
        let session_opts =
            SessionOptions { model: opts, ram_tier: Some(64 << 20), ..SessionOptions::default() };
        let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
        let mut session =
            MixSession::open(gguf, &shape, &tensors, vec![device], session_opts).unwrap();
        let n_expert = config.experts().count as u32;
        session.fill(&mut |_| (0..n_expert).collect()).unwrap();
        let mut logits = Vec::new();
        let mut at = 0;
        for rows in steps {
            let tokens = &prompt[at..at + rows];
            at += rows;
            let (wanted, given) =
                if rows > 8 { (MixWanted::Last, 1) } else { (MixWanted::All, rows) };
            let _ = session.step(&[MixRows { slot: 0, tokens, direct: true, wanted }]).unwrap();
            logits.extend((0..given).map(|r| session.logits(r).unwrap().to_vec()));
        }
        logits
    };
    let want = run(&merged, None);
    let got = run(&base, Some(set));
    let plain = run(&base, None);
    let mut worst = 0.0f64;
    let mut without = f64::INFINITY;
    for (r, (g, w)) in got.iter().zip(&want).enumerate() {
        check_logits(&format!("narrow latent.up, logits {r}"), g, w, &mut worst);
        without = without.min(rel_rms(&plain[r], w));
    }
    eprintln!(
        "RES mixture LoRA on narrow experts' latent.up in wide steps: logits within {worst:.2e} \
         rel RMS of merged weights, without the adapter at least {without:.2e}"
    );
    assert!(without > 0.05, "the adapter changes too little to be seen: {without:.2e}");
}

/// The matrices of Mistral 5 Nano's made-up model that `lora.rs` accepts, by kind.
fn nemochonk_targets(shape: &NanoShape) -> Vec<String> {
    let mut targets: Vec<String> = Vec::new();
    for (layer, kind) in shape.layers.iter().enumerate() {
        for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            targets.push(format!("blk.{layer}.{name}.weight"));
        }
        if kind.attention {
            for name in ["attn_q_b", "attn_k", "proj"] {
                targets.push(format!("blk.{layer}.indexer.{name}.weight"));
            }
        } else {
            for name in ["attn_gate", "ssm_alpha", "ssm_beta"] {
                targets.push(format!("blk.{layer}.{name}.weight"));
            }
        }
        match kind.second {
            Second::None => {}
            Second::Dense => {
                for name in ["ffn_up", "ffn_down"] {
                    targets.push(format!("blk.{layer}.{name}.weight"));
                }
            }
            Second::Experts => {
                for name in ["ffn_latent_down", "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp"] {
                    targets.push(format!("blk.{layer}.{name}.weight"));
                }
            }
        }
    }
    targets.extend(["output.weight".to_owned(), "token_embd.weight".to_owned()]);
    targets
}

fn nemochonk_lora_run(
    gguf: &Gguf,
    lora: Option<Arc<LoraSet>>,
    prompt: &[u32],
    steps: &[usize],
) -> Vec<Vec<f32>> {
    let (shape, tensors) = common::described(gguf);
    let opts = ModelOptions {
        part: MixOptions {
            precision: Precision::Exact,
            max_rows: 64,
            logit_rows: 8,
            window_rows: 0,
            max_slots: 1,
            cells: 256,
            pool_pages: 0,
            lora,
            ..MixOptions::default()
        },
        spread: MixSpread::Layers,
        in_ram: InRam::Never,
        reserve: Some(0),
        cpu_workers: Some(2),
        ..ModelOptions::default()
    };
    let session_opts =
        SessionOptions { model: opts, ram_tier: Some(64 << 20), ..SessionOptions::default() };
    let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
    let mut session = MixSession::open(gguf, &shape, &tensors, vec![device], session_opts).unwrap();
    let n_expert = shape.experts().count as u32;
    session.fill(&mut |_| (0..n_expert).collect()).unwrap();
    let mut logits = Vec::new();
    let mut at = 0;
    for &rows in steps {
        let tokens = &prompt[at..at + rows];
        at += rows;
        let (wanted, given) = if rows > 8 { (MixWanted::Last, 1) } else { (MixWanted::All, rows) };
        let _ = session.step(&[MixRows { slot: 0, tokens, direct: true, wanted }]).unwrap();
        logits.extend((0..given).map(|r| session.logits(r).unwrap().to_vec()));
    }
    logits
}

/// Mistral 5 Nano with an adapter on every kind of matrix its architecture has and `lora.rs`
/// accepts: attention q, k, v and output, the recurrent layer's projections and gate, the shared
/// experts and the dense parts, `ffn_latent_*`, the indexer, the output head and the token
/// embedding. Over several steps, one of them wide, at scale 1.0 the logits match the same model
/// with the deltas merged into its weights and differ from the plain model's; at scale 0 they
/// are the plain model's.
#[test]
fn nemochonk_lora_matches_its_merged_weights() {
    if !common::gpu::enabled() {
        eprintln!("skipped on CUDA: set ARES_TEST_CUDA=1");
        return;
    }
    let dir = temp_dir("nemochonk");
    // Every token takes every expert and reads every cell (the sequence is shorter than the
    // indexer's budget): no pick flips at a near tie, so what is left to differ is rounding.
    let shape = NanoShape { n_expert_used: 16, ..NanoShape::tiny() };
    let synthetic = Nano { shape, seed: 13, types: NanoTypes::F32 };
    let base_path = dir.join("base.gguf");
    std::fs::write(&base_path, synthetic.bytes(NanoHolds::Model)).unwrap();
    let base = Gguf::open(&base_path).unwrap();
    let targets = nemochonk_targets(&synthetic.shape);
    let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
    assert!(targets.iter().all(|name| base.tensor(name).is_some()), "{targets:?}");
    let adapter_path = dir.join("adapter.gguf");
    write_adapter(&base, "nemochonk", &targets, &adapter_path);

    let steps = [16usize, 8, 4, 2];
    let vocab = synthetic.shape.n_vocab as u32;
    let prompt: Vec<u32> =
        (0..steps.iter().sum::<usize>() as u32).map(|i| (i * 5 + 1) % vocab).collect();
    let plain = nemochonk_lora_run(&base, None, &prompt, &steps);
    let mut changed = f64::INFINITY;
    for scale in [1.0f32, 0.0] {
        let set = Arc::new(LoraSet::load(&base, &[(adapter_path.clone(), scale)]).unwrap());
        let merged_path = dir.join(format!("merged-{scale}.gguf"));
        merged_gguf(&base, &set, &[scale], &merged_path);
        let merged = Gguf::open(&merged_path).unwrap();
        let want = nemochonk_lora_run(&merged, None, &prompt, &steps);
        let got = nemochonk_lora_run(&base, Some(set), &prompt, &steps);
        assert_eq!(got.len(), want.len());
        let mut worst = 0.0f64;
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            check_logits(&format!("nemochonk LoRA scale {scale}, logits {r}"), g, w, &mut worst);
            if scale != 0.0 {
                changed = changed.min(rel_rms(&plain[r], w));
            }
        }
        eprintln!(
            "RES nemochonk LoRA scale {scale}: logits within {worst:.2e} rel RMS of merged \
             weights, the adapter changes them by at least {changed:.2e}"
        );
    }
    assert!(changed > 0.05, "the adapter changes too little to be seen: {changed:.2e}");
}

/// A strong adapter on every stream mixer alone, over prompts read in wide steps, whose mixers run
/// on kernels of their own with the delta added between them (`Part::wide_read`): with streams of
/// 256 values, where `down` is one product, and of 512, where it is cut along K into parts and the
/// delta goes into the first; as tensors of their own and merged with `inject`.
///
/// Every token takes every expert and every block of the attention layers' cells, so no pick flips
/// at a near tie: what is left to differ is rounding, and the logits are held to the merged weights
/// as closely as in the other tests. Without the adapter they are far off.
#[test]
fn mixture_lora_on_stream_mixers_matches_its_merged_weights_in_wide_steps() {
    if !common::gpu::enabled() {
        eprintln!("skipped on CUDA: set ARES_TEST_CUDA=1");
        return;
    }
    for (n_embd, merged_tensors) in [(256, false), (512, false), (512, true)] {
        let what = format!("streams of {n_embd}, merged tensors {merged_tensors}");
        let dir = temp_dir(&format!("mixture-wide-{n_embd}-{merged_tensors}"));
        let shape = Shape {
            n_embd,
            mixer_rank: 32,
            n_expert: 4,
            n_expert_used: 4,
            top_k: 256,
            ngram: None,
            ..Shape::small_kernels()
        };
        let synthetic = Synthetic { shape, seed: 13, types: Types::F32, lazy_type: None };
        let base_path = dir.join("base.gguf");
        let bytes =
            if merged_tensors { synthetic.bytes_merged(None, false) } else { synthetic.bytes() };
        std::fs::write(&base_path, bytes).unwrap();
        let base = Gguf::open(&base_path).unwrap();
        let matrices: &[&str] =
            if merged_tensors { &["down_inject", "up"] } else { &["down", "inject", "up"] };
        let targets: Vec<String> = (0..synthetic.shape.n_layer)
            .flat_map(|layer| ["attn", "ffn"].map(|half| (layer, half)))
            .flat_map(|(layer, half)| {
                matrices.iter().map(move |m| format!("blk.{layer}.hc_{half}_{m}.weight"))
            })
            .collect();
        let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
        assert!(targets.iter().all(|name| base.tensor(name).is_some()), "{targets:?}");
        let adapter_path = dir.join("adapter.gguf");
        write_adapter(&base, "qwen4exp", &targets, &adapter_path);
        let set = Arc::new(LoraSet::load(&base, &[(adapter_path, STRONG)]).unwrap());
        let merged_path = dir.join("merged.gguf");
        merged_gguf(&base, &set, &[STRONG], &merged_path);
        let merged = Gguf::open(&merged_path).unwrap();

        // Wide steps, of whose rows the last gives its logits, and one of eight rows after them,
        // whose rows read the state the wide ones left.
        let steps = [40usize, 24, 17, 9, 8];
        let vocab = synthetic.shape.n_vocab as u32;
        let prompt: Vec<u32> =
            (0..steps.iter().sum::<usize>() as u32).map(|i| (i * 5 + 1) % vocab).collect();
        let run = |gguf: &Gguf, lora: Option<Arc<LoraSet>>| -> Vec<Vec<f32>> {
            let config = Config::from_gguf(gguf).unwrap();
            let (shape, tensors) = common::described(gguf);
            let opts = ModelOptions {
                part: MixOptions {
                    precision: Precision::Exact,
                    max_rows: 64,
                    logit_rows: 8,
                    window_rows: 0,
                    max_slots: 1,
                    cells: 256,
                    pool_pages: 0,
                    lora,
                    ..MixOptions::default()
                },
                spread: MixSpread::Layers,
                // Its probe takes a layer with an expert to spare.
                in_ram: InRam::Never,
                reserve: Some(0),
                cpu_workers: Some(2),
                ..ModelOptions::default()
            };
            let session_opts = SessionOptions {
                model: opts,
                ram_tier: Some(64 << 20),
                ..SessionOptions::default()
            };
            let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
            let mut session =
                MixSession::open(gguf, &shape, &tensors, vec![device], session_opts).unwrap();
            let n_expert = config.experts().count as u32;
            session.fill(&mut |_| (0..n_expert).collect()).unwrap();
            let mut logits = Vec::new();
            let mut at = 0;
            for rows in steps {
                let tokens = &prompt[at..at + rows];
                at += rows;
                let (wanted, given) =
                    if rows > 8 { (MixWanted::Last, 1) } else { (MixWanted::All, rows) };
                let _ = session.step(&[MixRows { slot: 0, tokens, direct: true, wanted }]).unwrap();
                logits.extend((0..given).map(|r| session.logits(r).unwrap().to_vec()));
            }
            logits
        };
        let want = run(&merged, None);
        let got = run(&base, Some(set));
        let plain = run(&base, None);
        let mut worst = 0.0f64;
        let mut without = f64::INFINITY;
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            check_logits(&format!("{what}, logits {r}"), g, w, &mut worst);
            without = without.min(rel_rms(&plain[r], w));
        }
        eprintln!(
            "RES mixture LoRA on stream mixers in wide steps ({what}): logits within {worst:.2e} \
             rel RMS of merged weights, without the adapter at least {without:.2e}"
        );
        assert!(without > 0.1, "{what}: the adapter changes too little to be seen: {without:.2e}");
    }
}
