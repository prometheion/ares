//! The made-up models of an architecture for the suites of the pipelines: small files that cover
//! each kind of layer it has, each with the CPU reference it is held to.

use ares_core::GgmlType;
use ares_gguf::Gguf;

use super::{muse_glimmer as muse, qwen4exp as qwen4};
use crate::{muse_glimmer, qwen4exp, qwen35};

/// A made-up model of an architecture.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: &'static str,
    /// Its GGUF file.
    pub file: Vec<u8>,
    /// The length of a sequence that shows its layers at work: past a sliding window and round
    /// its ring, past the newest cells a format keeps exact, past an indexer's dense limit.
    pub cells: usize,
    reference: fn(&Gguf, &[u32]) -> Trace,
}

/// What the CPU reference computes of a sequence from its first token on.
#[derive(Clone, Debug)]
pub struct Trace {
    /// The residual after every layer (every stream of it), row after row.
    pub hidden: Vec<Vec<f32>>,
    /// The logits of every row.
    pub logits: Vec<Vec<f32>>,
}

impl Case {
    /// What the reference of the architecture computes of `tokens` with the model, whose file is
    /// open as `gguf`.
    pub fn trace(&self, gguf: &Gguf, tokens: &[u32]) -> Trace {
        (self.reference)(gguf, tokens)
    }
}

/// The made-up models of `architecture`, by its name in the table
/// ([`crate::architectures::ARCHITECTURES`]). An architecture without any fails the suites.
pub fn made_up(architecture: &str) -> Vec<Case> {
    match architecture {
        qwen35::config::ARCHITECTURE => qwen35_cases(),
        qwen4exp::config::ARCHITECTURE => qwen4exp_cases(),
        muse_glimmer::config::ARCHITECTURE => vec![Case {
            name: "sliding and global attention",
            file: muse::Shape::kernels().bytes(),
            cells: 560,
            reference: |gguf, tokens| {
                use muse_glimmer::{Config, LogitRows, Reference, SequenceState, Weights};
                let config = Config::from_gguf(gguf).unwrap();
                let weights = Weights::load(gguf, &config).unwrap();
                let mut state = SequenceState::new(&config);
                let window = Reference::new(&config, &weights)
                    .forward(&mut state, tokens, LogitRows::All)
                    .unwrap();
                Trace { logits: rows(&window.logits, config.n_vocab), hidden: window.hidden }
            },
        }],
        _ => Vec::new(),
    }
}

/// `values` in rows of `width`.
fn rows(values: &[f32], width: usize) -> Vec<Vec<f32>> {
    values.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

/// Four blocks at widths the device kernels take (heads of 256 for attention, of 128 for the
/// delta rule), two query heads per KV head: all recurrent, all attention, or in turn, with float
/// matrices, and in turn with matrices of `Q8_0`, whose products read 8-bit activations.
fn qwen35_cases() -> Vec<Case> {
    let case = |name, interval, matrix_type| {
        let shape = super::qwen35::Shape {
            n_layer: 4,
            n_embd: 256,
            n_ff: 256,
            n_vocab: 256,
            n_ctx: 1024,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 256,
            k_heads: 2,
            v_heads: 6,
            state: 128,
            interval,
            matrix_type,
            ..Default::default()
        };
        let file = super::qwen35::Synthetic::new(shape).builder().build();
        let reference = |gguf: &Gguf, tokens: &[u32]| {
            use qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
            let config = Config::from_gguf(gguf).unwrap();
            let weights = Weights::load(gguf, &config).unwrap();
            let mut state = SequenceState::new(&config);
            let window = Reference::new(&config, &weights)
                .forward(&mut state, tokens, LogitRows::All)
                .unwrap();
            Trace { logits: rows(&window.logits, config.n_vocab), hidden: window.hidden }
        };
        Case { name, file, cells: 560, reference }
    };
    vec![
        case("recurrent", 5, GgmlType::F32),
        case("attention", 1, GgmlType::F32),
        case("recurrent and attention", 2, GgmlType::F32),
        case("recurrent and attention in Q8_0", 2, GgmlType::Q8_0),
    ]
}

/// The dense Qwen4 at sizes the kernels take, and the mixture with its n-gram layer.
fn qwen4exp_cases() -> Vec<Case> {
    let case = |name, file, cells| {
        let reference = |gguf: &Gguf, tokens: &[u32]| {
            use qwen4exp::{Config, LogitRows, Reference, SequenceState, Weights};
            let config = Config::from_gguf(gguf).unwrap();
            let weights = Weights::load(gguf, &config).unwrap();
            let mut state = SequenceState::new(&config);
            let window = Reference::new(&config, &weights)
                .forward(&mut state, tokens, LogitRows::All)
                .unwrap();
            Trace { logits: rows(&window.logits, config.n_vocab), hidden: window.residual }
        };
        Case { name, file, cells, reference }
    };
    let shape = qwen4::Shape::small_dense_kernels();
    let dense = qwen4::Synthetic { shape, ..qwen4::Synthetic::small(7) };
    // Two devices that share the layers own half of each layer's experts: more than a step of eight
    // rows can pick, so that a tier smaller than that misses some.
    let mut mixture = qwen4::Synthetic::small_kernels(5);
    mixture.shape.n_expert = 96;
    vec![
        case("streams, a dense part and an indexer", dense.bytes(), 300),
        case(
            "streams, experts, an indexer and an n-gram layer",
            mixture.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0),
            64,
        ),
    ]
}
