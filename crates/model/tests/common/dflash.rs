//! A small DFlash drafter with made-up weights, written with `GgufBuilder`.

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

/// The tokens of [`small`]'s vocabulary.
pub const VOCAB: u64 = 96;

/// A DFlash drafter of a model of width 256 and 4 layers, one layer of its own, its matrices
/// normal numbers in Q8_0; `causal` is its `attention.causal`. Its heads of 64 are the CPU
/// reference's alone.
pub fn small(causal: bool) -> GgufBuilder {
    shaped(causal, 4, 64)
}

/// [`small`] with a chosen `block_count`, for tests of the reader's bounds.
pub fn with_block_count(block_count: u64) -> GgufBuilder {
    shaped_with_block_count(false, 4, 64, block_count)
}

/// [`small`] with two heads of 128, the width the device's kernels take.
#[allow(dead_code)]
pub fn on_device(causal: bool) -> GgufBuilder {
    shaped(causal, 2, 128)
}

/// [`on_device`] with the target layers `target_layers` and the tap `tap` (`None`: the key is
/// absent, the model's default).
pub fn on_device_taps(causal: bool, target_layers: &[u32], tap: Option<&str>) -> GgufBuilder {
    shaped_full(causal, 2, 128, 1, target_layers, tap)
}

fn shaped(causal: bool, heads: u64, head: u64) -> GgufBuilder {
    shaped_with_block_count(causal, heads, head, 1)
}

fn shaped_with_block_count(causal: bool, heads: u64, head: u64, block_count: u64) -> GgufBuilder {
    shaped_full(causal, heads, head, block_count, &[1, 3], None)
}

fn shaped_full(
    causal: bool,
    heads: u64,
    head: u64,
    block_count: u64,
    target_layers: &[u32],
    tap: Option<&str>,
) -> GgufBuilder {
    let (d, ff, rank, vocab) = (256u64, 512u64, 256u64, VOCAB);
    let key = |what: &str| format!("dflash.{what}");
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut values = |n: u64| -> Vec<f32> {
        let mut normal = || {
            let mut unit = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (unit(), unit());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        };
        (0..n).map(|_| (normal() * 0.05) as f32).collect()
    };
    let words: Vec<String> = (0..vocab).map(|i| format!("w{i}")).collect();
    let mut file = GgufBuilder::new()
        .str("general.architecture", "dflash")
        .str("general.license", "apache-2.0")
        .u64(&key("block_count"), block_count)
        .u32(&key("context_length"), 4096)
        .u32(&key("embedding_length"), d as u32)
        .u32(&key("feed_forward_length"), ff as u32)
        .u32(&key("attention.head_count"), heads as u32)
        .u32(&key("attention.head_count_kv"), 2)
        .bool(&key("attention.causal"), causal)
        .f32(&key("rope.freq_base"), 10000.0)
        .f32(&key("attention.layer_norm_rms_epsilon"), 1e-6)
        .u32(&key("attention.key_length"), head as u32)
        .u32(&key("attention.value_length"), head as u32)
        .u32(&key("block_size"), 4)
        .u32(&key("conv_kernel_size"), 2)
        .u32(&key("conv_group_size"), 16)
        .u32(&key("selector_rank"), rank as u32)
        .u32(&key("selector_top_k"), 4)
        .u32_array(&key("target_layers"), target_layers)
        .u32(&key("attention.sliding_window"), 64)
        .bool_array(&key("attention.sliding_window_pattern"), &[true])
        .str_array("tokenizer.ggml.tokens", &words)
        .str_array("tokenizer.ggml.merges", &["a b", "c d"])
        .str("tokenizer.chat_template", "{{ messages }}")
        .u32("tokenizer.ggml.mask_token_id", 3);
    if let Some(tap) = tap {
        file = file.str(&key("target_feature_tap"), tap);
    }
    let conv = d / 16 * 2 * 2;
    for (name, columns, rows) in [
        ("fc.weight", target_layers.len() as u64 * d, d),
        ("selector_hidden.weight", d, rank),
        ("selector_successor.weight", rank, vocab),
        ("selector_predecessor.weight", rank, vocab),
        ("blk.0.attn_conv_proj.weight", d, conv),
        ("blk.0.attn_q.weight", d, heads * head),
        ("blk.0.attn_k.weight", d, 2 * head),
        ("blk.0.attn_v.weight", d, 2 * head),
        ("blk.0.attn_output.weight", heads * head, d),
        ("blk.0.ffn_conv_proj.weight", d, conv),
        ("blk.0.ffn_gate.weight", d, ff),
        ("blk.0.ffn_up.weight", d, ff),
        ("blk.0.ffn_down.weight", ff, d),
    ] {
        let mut data = vec![0; GgmlType::Q8_0.bytes_for(columns * rows).unwrap() as usize];
        ares_quant::quantize(GgmlType::Q8_0, &values(columns * rows), &mut data).unwrap();
        file = file.tensor(name, &[columns, rows], GgmlType::Q8_0, data);
    }
    for (name, dims) in [
        ("enc.output_norm.weight", vec![d]),
        ("output_norm.weight", vec![d]),
        ("blk.0.attn_norm.weight", vec![d]),
        ("blk.0.ffn_norm.weight", vec![d]),
        ("blk.0.attn_q_norm.weight", vec![head]),
        ("blk.0.attn_k_norm.weight", vec![head]),
        ("blk.0.attn_conv_base", vec![d, 2, 2]),
        ("blk.0.ffn_conv_base", vec![d, 2, 2]),
    ] {
        let ones: Vec<f32> = values(dims.iter().product()).iter().map(|v| 1.0 + v).collect();
        file = file.tensor_f32(name, &dims, &ones);
    }
    file
}
