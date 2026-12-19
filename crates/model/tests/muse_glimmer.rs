//! The configuration, the weight table and the CPU reference of `muse-glimmer` on a small
//! made-up model.

use std::path::PathBuf;

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::muse_glimmer::{Config, LogitRows, Reference, SequenceState, Weights};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "ares-muse-{tag}-{}-{}",
            std::process::id(),
            rand_suffix()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rand_suffix() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(std::process::id() as u64);
    h.finish()
}

fn values(count: usize, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed);
            let top = ((x >> 33) as u32) % 2001;
            (top as f32 - 1000.0) / 1000.0 * 0.15
        })
        .collect()
}

fn matrix(builder: GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) -> GgufBuilder {
    let vals = values(cols * rows, seed);
    builder.tensor_f32(name, &[cols as u64, rows as u64], &vals)
}

fn vector(builder: GgufBuilder, name: &str, len: usize, value: f32) -> GgufBuilder {
    builder.tensor_f32(name, &[len as u64], &vec![value; len])
}

/// A small four-layer model: two sliding-window layers with RoPE, then a global layer without
/// RoPE, then a sliding layer.
fn builder(n_layer: usize, sliding: &[bool], window: usize) -> GgufBuilder {
    let (n_embd, n_ff, n_vocab, n_head, n_head_kv, head_dim) =
        (128usize, 128usize, 32usize, 2usize, 1usize, 128usize);
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let mut b = GgufBuilder::new()
        .str("general.architecture", "muse-glimmer")
        .u32("muse-glimmer.block_count", n_layer as u32)
        .u32("muse-glimmer.context_length", 64)
        .u32("muse-glimmer.embedding_length", n_embd as u32)
        .u32("muse-glimmer.feed_forward_length", n_ff as u32)
        .u32("muse-glimmer.attention.head_count", n_head as u32)
        .u32("muse-glimmer.attention.head_count_kv", n_head_kv as u32)
        .u32("muse-glimmer.attention.key_length", head_dim as u32)
        .u32("muse-glimmer.attention.value_length", head_dim as u32)
        .f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .u32("muse-glimmer.attention.sliding_window", window as u32)
        .bool_array("muse-glimmer.attention.sliding_window_pattern", sliding)
        .f32("muse-glimmer.rope.freq_base", 500_000.0)
        .f32("muse-glimmer.final_logit_softcapping", 20.0)
        .f32("muse-glimmer.logit_scale", 0.19611613);
    b = matrix(b, "token_embd.weight", n_embd, n_vocab, 1);
    b = vector(b, "output_norm.weight", n_embd, 1.0);
    b = matrix(b, "output.weight", n_embd, n_vocab, 2);
    for layer in 0..n_layer {
        let pre = format!("blk.{layer}");
        let seed = 100 * (layer as u64 + 1);
        b = vector(b, &format!("{pre}.attn_norm.weight"), n_embd, 1.0);
        b = vector(b, &format!("{pre}.post_attention_norm.weight"), n_embd, 1.0);
        b = vector(b, &format!("{pre}.ffn_norm.weight"), n_embd, 1.0);
        b = vector(b, &format!("{pre}.post_ffw_norm.weight"), n_embd, 1.0);
        b = matrix(b, &format!("{pre}.attn_q.weight"), n_embd, q_dim, seed + 1);
        b = matrix(b, &format!("{pre}.attn_gate.weight"), n_embd, q_dim, seed + 2);
        b = matrix(b, &format!("{pre}.attn_k.weight"), n_embd, kv_dim, seed + 3);
        b = matrix(b, &format!("{pre}.attn_v.weight"), n_embd, kv_dim, seed + 4);
        b = matrix(b, &format!("{pre}.attn_output.weight"), q_dim, n_embd, seed + 5);
        b = vector(b, &format!("{pre}.attn_q_norm.weight"), head_dim, 1.0);
        b = vector(b, &format!("{pre}.attn_k_norm.weight"), head_dim, 1.0);
        b = matrix(b, &format!("{pre}.ffn_gate.weight"), n_embd, n_ff, seed + 6);
        b = matrix(b, &format!("{pre}.ffn_up.weight"), n_embd, n_ff, seed + 7);
        b = matrix(b, &format!("{pre}.ffn_down.weight"), n_ff, n_embd, seed + 8);
    }
    b
}

fn with_model<R>(builder: GgufBuilder, run: impl FnOnce(&Config, &Weights<'_>) -> R) -> R {
    let dir = TempDir::new("model");
    let gguf = Gguf::open(dir.file("model.gguf", &builder.build())).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    run(&config, &weights)
}

#[test]
fn the_configuration_and_shape_carry_the_sliding_pattern_and_rope() {
    let sliding = [true, true, false, true];
    with_model(builder(4, &sliding, 4), |c, w| {
        assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_vocab, c.n_ctx), (4, 128, 128, 32, 64));
        assert_eq!(c.attention.rope.dim, 128);
        assert!(c.attention.rope.normal);
        assert_eq!(c.attention.rope.sections.iter().sum::<usize>(), 64);
        assert_eq!(c.sliding, sliding);
        assert_eq!(w.layers.len(), 4);
        assert_eq!(w.layers[0].attention.gate.rows(), 256);
        let shape = c.shape();
        assert_eq!(shape.windows, vec![Some(4), Some(4), None, Some(4)]);
        assert_eq!(shape.rotary, vec![true, true, false, true]);
        assert_eq!(shape.post_norm_eps, 1e-8);
        assert!(shape.embedding_norm);
        assert_eq!(shape.logit_plus(), (Some(0.19611613), Some(20.0)));
    });
}

trait ShapeExt {
    fn logit_plus(&self) -> (Option<f32>, Option<f32>);
}
impl ShapeExt for ares_model::dense::Shape {
    fn logit_plus(&self) -> (Option<f32>, Option<f32>) {
        (self.logit_scale, self.logit_softcap)
    }
}

#[test]
fn the_reference_window_masks_stay_within_their_window() {
    for sliding in [[true, true, true, true], [true, true, false, true]] {
        let b = builder(4, &sliding, 4);
        with_model(b, |c, w| {
            let reference = Reference::new(c, w).threads(2);
            let mut x = vec![0.0f32; 8 * 128];
            for row in 0..8 {
                w.token_embd.decode_row(row + 1, &mut x[row * 128..(row + 1) * 128]);
            }
            let mut other = x.clone();
            for v in &mut other[..128] {
                *v += 0.25;
            }
            let state = SequenceState::new(c);
            let a = reference.block(0, &state, &x);
            let b = reference.block(0, &state, &other);
            assert_eq!(&a[7 * 128..8 * 128], &b[7 * 128..8 * 128], "sliding layer {sliding:?}");
            if !sliding[2] {
                let a = reference.block(2, &state, &x);
                let b = reference.block(2, &state, &other);
                assert_ne!(
                    &a[7 * 128..8 * 128],
                    &b[7 * 128..8 * 128],
                    "the global layer must see row 0"
                );
            }
        });
    }
}

#[test]
fn the_reference_commits_a_prefix_and_continues_the_same_way() {
    with_model(builder(4, &[true, true, false, true], 4), |c, w| {
        let reference = Reference::new(c, w).threads(2);
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let mut whole = SequenceState::new(c);
        let full = reference.forward(&mut whole, &tokens, LogitRows::All).unwrap();
        let mut split = SequenceState::new(c);
        let first = reference.forward(&mut split, &tokens[..3], LogitRows::None).unwrap();
        assert_eq!(first.rows(), 3);
        let second = reference.forward(&mut split, &tokens[3..], LogitRows::All).unwrap();
        for (layer, whole) in full.hidden.iter().enumerate() {
            for row in 0..second.rows() {
                let at = (row + 3) * 128;
                assert_eq!(
                    &whole[at..at + 128],
                    &second.hidden[layer][row * 128..(row + 1) * 128],
                    "layer {layer} row {row}"
                );
            }
        }
        let a = full.logits_of(7).unwrap();
        let b = second.logits_of(4).unwrap();
        assert_eq!(a.len(), 32);
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-5, "{x} != {y}");
        }
        // The logits are scaled and soft-capped.
        assert!(a.iter().all(|v| v.abs() <= 20.0 + 1e-4));
    });
}
