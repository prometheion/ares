//! LoRA adapters on the dense pipeline: a GGUF adapter in llama.cpp's format against the CPU
//! reference with the same delta added to the weights.
//!
//! Needs `ARES_TEST_CUDA=1` (CUDA) or `ARES_TEST_VULKAN=1` (Vulkan).

mod common;

use std::sync::Arc;

use ares_cuda::Precision;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::lora::{LoraSet, PairKind};
use ares_model::qwen35::Config;
use ares_model::qwen35::device::{Layouts, Options, Qwen35, Rows, Session, Spread, Wanted};
use common::gpu::TestDevice;
use common::helpers::{argmax, is_near_best, rel_max};
use common::{Spec, Synth, TempDir, naive};

/// The model and adapter files of the test.
struct Files {
    _dir: TempDir,
    model: std::path::PathBuf,
    adapter: std::path::PathBuf,
    second: std::path::PathBuf,
}

fn adapter_tensor(builder: GgufBuilder, name: &str, dims: &[u64], values: &[f32]) -> GgufBuilder {
    builder.tensor_f32(name, dims, values)
}

/// Adds the pair's delta to `W` (rows of `cols` values), for a normal matrix.
fn merge_matrix(values: &mut [f32], cols: usize, a: &[f32], b: &[f32], rank: usize, factor: f32) {
    let rows = values.len() / cols;
    for r in 0..rows {
        for c in 0..cols {
            let mut sum = 0.0f32;
            for k in 0..rank {
                sum += b[r * rank + k] * a[k * cols + c];
            }
            values[r * cols + c] += factor * sum;
        }
    }
}

fn make(model: &Synth) -> Files {
    let dir = TempDir::new("qwen35-lora");
    let model_path = dir.file("model.gguf", &model.builder().build());
    let gguf = Gguf::open(&model_path).unwrap();
    let rank: usize = 4;
    let alpha = 8.0f32;

    let mut adapter = GgufBuilder::new()
        .str("general.type", "adapter")
        .str("general.architecture", "qwen35")
        .str("adapter.type", "lora")
        .f32("adapter.lora.alpha", alpha);

    // A helper to make A and B values with a fixed pattern per tensor.
    let fill = |seed: usize, n: usize| -> Vec<f32> {
        (0..n).map(|i| (((seed + i) % 13) as f32 - 6.0) * 0.01).collect()
    };

    let c = Config::from_gguf(&gguf).unwrap();
    let n_embd = c.n_embd;
    let target = |name: &str,
                  cols: usize,
                  rows: usize,
                  rank: usize,
                  seed: usize,
                  builder: GgufBuilder| {
        let a = fill(seed, cols * rank);
        let b = fill(seed + 3, rows * rank);
        adapter_tensor(builder.clone(), &format!("{name}.lora_a"), &[cols as u64, rank as u64], &a)
            .tensor_f32(&format!("{name}.lora_b"), &[rank as u64, rows as u64], &b)
    };
    adapter = target("blk.0.attn_qkv.weight", n_embd, c.recurrent.conv_dim(), rank, 1, adapter);
    // The recurrent block's output projection reads the gated norm's f32 result for its delta.
    adapter = target("blk.0.ssm_out.weight", c.recurrent.value_dim(), n_embd, rank, 5, adapter);
    adapter = target("blk.0.ffn_down.weight", c.n_ff, n_embd, rank, 7, adapter);
    if !model.shape.tied {
        adapter = target("output.weight", n_embd, c.n_vocab, rank, 11, adapter);
    }
    // The attention layer of the default spec.
    let layer = c.n_layer - 1;
    adapter = target(
        &format!("blk.{layer}.attn_output.weight"),
        c.attention.n_head * c.attention.head_dim,
        n_embd,
        rank,
        13,
        adapter,
    );
    // The embedding table's flipped pair: A has a row of rank values per token, B maps rank to
    // n_embd.
    let a = fill(17, c.n_vocab * rank);
    let b = fill(19, n_embd * rank);
    adapter = adapter
        .tensor_f32("token_embd.weight.lora_a", &[rank as u64, c.n_vocab as u64], &a)
        .tensor_f32("token_embd.weight.lora_b", &[rank as u64, n_embd as u64], &b);

    let adapter_path = dir.file("adapter.gguf", &adapter.build());

    // A second adapter with a rank of its own and its starting scale, targeting the same
    // down projection and another matrix.
    let rank2 = 2usize;
    let mut second = GgufBuilder::new()
        .str("general.type", "adapter")
        .str("general.architecture", "qwen35")
        .str("adapter.type", "lora");
    second = target("blk.0.ffn_down.weight", c.n_ff, n_embd, rank2, 23, second);
    second = target(
        &format!("blk.{layer}.attn_v.weight"),
        n_embd,
        c.attention.n_head_kv * c.attention.head_dim,
        rank2,
        29,
        second,
    );
    let second_path = dir.file("second.gguf", &second.build());
    Files { _dir: dir, model: model_path, adapter: adapter_path, second: second_path }
}

/// The model's tensors with the same deltas added, for the reference, at `scales` (one per
/// adapter).
fn merged_scaled(model: &Synth, set: &LoraSet, scales: &[f32]) -> Synth {
    let mut out = model.clone();
    for (adapter, &factor) in set.adapters.iter().zip(scales) {
        for (name, pair) in &adapter.pairs {
            let rank = pair.rank as usize;
            let tensor = out.tensors.iter_mut().find(|t| t.name == *name).unwrap();
            match pair.kind {
                PairKind::Matrix => {
                    let cols = pair.n_in as usize;
                    merge_matrix(&mut tensor.values, cols, &pair.a, &pair.b, rank, factor);
                }
                PairKind::Embedding => {
                    let n_embd = pair.n_in as usize;
                    let vocab = pair.n_out as usize;
                    for token in 0..vocab {
                        for j in 0..n_embd {
                            let mut sum = 0.0f32;
                            for k in 0..rank {
                                sum += pair.b[j * rank + k] * pair.a[token * rank + k];
                            }
                            tensor.values[token * n_embd + j] += factor * sum;
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn a_lora_adapter_matches_the_merged_weights_on_every_layout() {
    if common::gpu::enabled() {
        run_on::<ares_cuda::Device>();
    }
    if common::gpu::vulkan_enabled() {
        run_on::<ares_vulkan::Device>();
    }
}

/// The argmax token of floating-point reference logits.
fn pick_f64<'a>(logits: impl Iterator<Item = &'a f64>) -> u32 {
    logits.enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(token, _)| token as u32)
}

/// Compares scored rows with reference logits.
fn compare_rows(label: &str, got: &[Vec<f32>], want: &[Vec<f64>], vocab: usize) {
    assert_eq!(got.len(), want.len(), "{label}: rows");
    for (r, (g, w)) in got.iter().zip(want).enumerate() {
        let expected: Vec<f32> = w.iter().take(vocab).map(|v| *v as f32).collect();
        let err = rel_max(g, &expected);
        assert!(err < 1e-2, "{label}, row {r}: rel max {err}");
        let pick = argmax(g);
        assert!(
            pick == argmax(&expected) || is_near_best(pick, &expected, err),
            "{label}, row {r}: pick {pick}, reference {}",
            argmax(&expected)
        );
    }
}

fn run_on<D: TestDevice>() {
    for tied in [false, true] {
        let spec = Spec {
            n_layer: 4,
            n_embd: 256,
            n_ff: 256,
            n_vocab: 128,
            n_head: 2,
            n_head_kv: 1,
            head_dim: 256,
            k_heads: 2,
            v_heads: 6,
            state: 128,
            nextn: false,
            tied,
            ..Spec::default()
        };
        let model = Synth::new(spec);
        let files = make(&model);
        let gguf = Gguf::open(&files.model).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        let set = Arc::new(
            LoraSet::load(&gguf, &[(files.adapter.clone(), 1.0), (files.second.clone(), 0.25)])
                .unwrap(),
        );
        assert_eq!(set.max_rank, 4);
        let expected_synth = merged_scaled(&model, &set, &set.initial_scales());
        let tokens: Vec<u32> = (0..9).map(|i| (i * 7 + 3) as u32 % c.n_vocab as u32).collect();
        let reference = naive(&expected_synth, &tokens);

        let two = D::count() >= 2;
        let mut placements: Vec<(&str, Spread, Vec<u32>)> =
            vec![("single", Spread::Single, vec![0])];
        if two && D::TENSOR_SPLIT {
            placements.push(("tensor", Spread::Tensor(vec![0.5, 0.5]), vec![0, 1]));
        }
        if two {
            placements.push(("layer", Spread::Layer(vec![0.5, 0.5]), vec![0, 1]));
        }
        for layouts in [Layouts::File, Layouts::Device] {
            for precision in [Precision::Exact, Precision::Fast] {
                for (placement, spread, ordinals) in &placements {
                    let options = Options {
                        precision,
                        layouts,
                        lora: Some(set.clone()),
                        max_rows: 64,
                        logit_rows: 64,
                        window_rows: 16,
                        pipeline_rows: 16,
                        ..Options::default()
                    };
                    let gguf = Gguf::open(&files.model).unwrap();
                    let tokenizer = common::model::byte_tokenizer(None);
                    let model =
                        Arc::new(Qwen35::new(gguf, tokenizer, "q", spread, options, 512).unwrap());
                    let devices: Vec<D> = ordinals.iter().map(|d| D::open(*d)).collect();
                    let mut session = Session::start(model, devices, 2, 512, 256 << 20).unwrap();
                    let label = format!("tied {tied}, {layouts:?}, {precision:?}, {placement}");
                    // The prompt of nine rows.
                    let scores: Vec<(u32, u32)> = (0..tokens.len() as u32)
                        .flat_map(|r| (0..c.n_vocab as u32).map(move |t| (r, t)))
                        .collect();
                    let out = session
                        .step_scored(
                            &[Rows {
                                slot: 0,
                                position: 0,
                                tokens: &tokens,
                                direct: true,
                                wanted: Wanted::All,
                            }],
                            ares_model::qwen35::device::Scoring { top: 0, scores: &scores },
                        )
                        .unwrap();
                    let got: Vec<Vec<f32>> =
                        out.scores.chunks_exact(c.n_vocab).map(|row| row.to_vec()).collect();
                    compare_rows(&label, &got, &reference.logits, c.n_vocab);
                    // Three decode steps on the same sequence.
                    let mut sequence = tokens.clone();
                    for decode in 0..3 {
                        let next =
                            pick_f64(reference.logits.last().unwrap().iter().take(c.n_vocab));
                        sequence.push(next);
                        let token = [next];
                        let scores: Vec<(u32, u32)> =
                            (0..c.n_vocab as u32).map(|t| (0, t)).collect();
                        let out = session
                            .step_scored(
                                &[Rows {
                                    slot: 0,
                                    position: (sequence.len() - 1) as u32,
                                    tokens: &token,
                                    direct: true,
                                    wanted: Wanted::Last,
                                }],
                                ares_model::qwen35::device::Scoring { top: 0, scores: &scores },
                            )
                            .unwrap();
                        let got = vec![out.scores.to_vec()];
                        let reference = naive(&expected_synth, &sequence);
                        let label = format!("{label}, decode {decode}");
                        compare_rows(
                            &label,
                            &got,
                            &reference.logits[sequence.len() - 1..],
                            c.n_vocab,
                        );
                    }
                    // A wide prompt of the widest step, in groups where split by pipeline_rows.
                    let wide_tokens: Vec<u32> =
                        (0..64).map(|i| (i * 5 + 3) as u32 % c.n_vocab as u32).collect();
                    let scores: Vec<(u32, u32)> = (0..wide_tokens.len() as u32)
                        .flat_map(|r| (0..c.n_vocab as u32).map(move |t| (r, t)))
                        .collect();
                    let out = session
                        .step_scored(
                            &[Rows {
                                slot: 1,
                                position: 0,
                                tokens: &wide_tokens,
                                direct: true,
                                wanted: Wanted::All,
                            }],
                            ares_model::qwen35::device::Scoring { top: 0, scores: &scores },
                        )
                        .unwrap();
                    let got: Vec<Vec<f32>> =
                        out.scores.chunks_exact(c.n_vocab).map(|row| row.to_vec()).collect();
                    let wide_reference = naive(&expected_synth, &wide_tokens);
                    let label = format!("{label}, wide prompt");
                    compare_rows(&label, &got, &wide_reference.logits, c.n_vocab);
                }
            }
        }
    }
}

/// Per-row scales apply to the rows that use them, and the output head reads the scales of
/// the wanted rows (not the first rows of the step).
#[test]
fn per_row_lora_scales_reach_the_wanted_rows_and_the_head() {
    if common::gpu::enabled() {
        per_row_on::<ares_cuda::Device>();
    }
    if common::gpu::vulkan_enabled() {
        per_row_on::<ares_vulkan::Device>();
    }
}

fn per_row_on<D: TestDevice>() {
    let spec = Spec {
        n_layer: 4,
        n_embd: 256,
        n_ff: 256,
        n_vocab: 128,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 256,
        k_heads: 2,
        v_heads: 6,
        state: 128,
        nextn: false,
        tied: false,
        ..Spec::default()
    };
    let model = Synth::new(spec);
    let files = make(&model);
    let gguf = Gguf::open(&files.model).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let set = Arc::new(
        LoraSet::load(&gguf, &[(files.adapter.clone(), 1.0), (files.second.clone(), 0.25)])
            .unwrap(),
    );
    let options = Options {
        precision: Precision::Exact,
        layouts: Layouts::File,
        lora: Some(set.clone()),
        max_rows: 64,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    };
    let tokenizer = common::model::byte_tokenizer(None);
    let dense = Arc::new(
        Qwen35::new(
            gguf,
            tokenizer,
            "q",
            &ares_model::qwen35::device::Spread::Single,
            options,
            512,
        )
        .unwrap(),
    );
    let device = D::open(0);
    let mut session = Session::start(dense, vec![device], 2, 512, 256 << 20).unwrap();
    let tokens0: Vec<u32> = vec![11, 23, 37];
    let tokens1: Vec<u32> = vec![5, 19];
    let vocab = c.n_vocab as u32;
    // Five rows: the first sequence's three, then the second's two. A sequence's rows apply the
    // same scales (its earlier rows write the K/V its later rows attend); the two sequences
    // differ, and the wanted rows are row 2 and row 4, not the first row of the step.
    let row_scales: [[f32; 2]; 5] = [[1.5, 0.0], [1.5, 0.0], [1.5, 0.0], [0.0, 2.0], [0.0, 2.0]];
    session.set_lora_row_scales(Some(row_scales.iter().flatten().copied().collect()));
    let scores: Vec<(u32, u32)> = (0..2).flat_map(|r| (0..vocab).map(move |t| (r, t))).collect();
    let out = session
        .step_scored(
            &[
                Rows { slot: 0, position: 0, tokens: &tokens0, direct: true, wanted: Wanted::Last },
                Rows { slot: 1, position: 0, tokens: &tokens1, direct: true, wanted: Wanted::Last },
            ],
            ares_model::qwen35::device::Scoring { top: 0, scores: &scores },
        )
        .unwrap();
    let got: Vec<Vec<f32>> = out.scores.chunks_exact(c.n_vocab).map(|row| row.to_vec()).collect();
    let want = [
        (merged_scaled(&model, &set, &[1.5, 0.0]), &tokens0),
        (merged_scaled(&model, &set, &[0.0, 2.0]), &tokens1),
    ];
    for (i, (weights, tokens)) in want.iter().enumerate() {
        let reference = naive(weights, tokens);
        let last = reference.logits[tokens.len() - 1]
            .iter()
            .take(c.n_vocab)
            .map(|v| *v as f32)
            .collect::<Vec<f32>>();
        let err = rel_max(&got[i], &last);
        assert!(err < 1e-2, "wanted row {i}: rel max {err}");
        assert_eq!(argmax(&got[i]), argmax(&last), "wanted row {i}: pick");
    }
}
