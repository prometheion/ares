//! The made-up models of an architecture for the suites of the pipelines: small files that cover
//! each kind of layer it has, each with the CPU reference it is held to.

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_gpu::IndexNorm;

use super::{muse_glimmer as muse, qwen4exp as qwen4};
use crate::dense::reference::{self, Trace};
use crate::files::Matrix;
use crate::pipeline::shape::{CellScore, Indexer, QueryNorm};
use crate::pipeline::{
    GateTensors, IndexerTensors, LayerKind, MixerTensors, NormTensors, Shape, Tensors,
};
use crate::{architectures, muse_glimmer, qwen4exp, qwen35};

/// A made-up model of an architecture.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: &'static str,
    /// Its GGUF file.
    pub file: Vec<u8>,
    /// The length of a sequence that shows its layers at work: past a sliding window and round
    /// its ring, past the newest cells a format keeps exact, past an indexer's dense limit.
    pub cells: usize,
    /// How far the pipelines' logits may be from the reference's, relative: what the kernels
    /// round for this model, with room.
    pub logits_within: f64,
    /// How far behind the best token of the reference, in parts of its logits' RMS, a pick may be
    /// where a prompt's step is handed over in groups of eight rows, which the decode kernels take.
    pub grouped_picks_within: f64,
    held_to: HeldTo,
}

/// What a case is held to.
#[derive(Clone, Copy, Debug)]
enum HeldTo {
    /// The reference of its architecture.
    Architecture(fn(&Gguf, &[u32]) -> Trace),
    /// The reference that reads the description ([`reference::run`]), for a model no file of an
    /// architecture describes: the description of the file with this change.
    Description(fn(&mut Shape, &mut Tensors<'_>)),
}

impl Case {
    /// Whether the file is the whole model, which the pipeline opens as any other. A case whose
    /// description is changed runs where the shape and the tensors are given apart
    /// ([`crate::dense::Harness`]).
    pub fn is_its_file(&self) -> bool {
        matches!(self.held_to, HeldTo::Architecture(_))
    }

    /// The description of the model whose file is open as `gguf`.
    pub fn describe<'g>(&self, gguf: &'g Gguf) -> (Shape, Tensors<'g>) {
        let architecture = architectures::of(gguf).unwrap();
        let mut shape = (architecture.shape)(gguf).unwrap();
        let mut tensors = (architecture.tensors)(gguf).unwrap();
        if let HeldTo::Description(change) = self.held_to {
            change(&mut shape, &mut tensors);
        }
        (shape, tensors)
    }

    /// What the CPU reference computes of `tokens` with the model whose file is open as `gguf`.
    pub fn trace(&self, gguf: &Gguf, tokens: &[u32]) -> Trace {
        match self.held_to {
            HeldTo::Architecture(run) => run(gguf, tokens),
            HeldTo::Description(_) => {
                let (shape, tensors) = self.describe(gguf);
                reference::run(&shape, &tensors, tokens)
            }
        }
    }
}

/// How far behind the best token of the reference a pick may be ([`Case::grouped_picks_within`]) in
/// whole steps, and for most models in groups.
pub const PICKS_WITHIN: f64 = 0.13;

/// The made-up models of `architecture`, by its name in the table
/// ([`crate::architectures::ARCHITECTURES`]). An architecture without any fails the suites.
pub fn made_up(architecture: &str) -> Vec<Case> {
    match architecture {
        qwen35::config::ARCHITECTURE => qwen35_cases(),
        qwen4exp::config::ARCHITECTURE => qwen4exp_cases(),
        muse_glimmer::config::ARCHITECTURE => muse_glimmer_cases(),
        _ => Vec::new(),
    }
}

/// `values` in rows of `width`.
fn rows(values: &[f32], width: usize) -> Vec<Vec<f32>> {
    values.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

/// The attention of every layer without a gate and without norms of its heads.
fn bare_heads(_: &mut Shape, w: &mut Tensors<'_>) {
    without_norms(w);
    for layer in &mut w.layers {
        if let MixerTensors::Attention(attention) = &mut layer.mixer {
            attention.gate = GateTensors::None;
        }
    }
}

/// Attention as Mistral 5 Nano has it, whose own file has other parts that no pipeline runs yet:
/// bare heads without a rotation, and an indexer that scores every cell alone, with a weight for
/// each of its four heads, a layer norm of the keys and one of what the queries are made of. The
/// matrices are rows of others of the file, the weights' in F32 whatever the others are, as the
/// published files have them.
fn weighted_single_cells(shape: &mut Shape, w: &mut Tensors<'_>) {
    bare_heads(shape, w);
    // The file's queries have the gates in their matrix, which this attention has none of.
    let queries = shape.attention.n_head * shape.attention.head_dim;
    for layer in &mut w.layers {
        if let MixerTensors::Attention(attention) = &mut layer.mixer {
            attention.q = attention.q.slice(0..queries);
        }
    }
    let (n_head, key_dim) = (4, 128);
    let indexer = Indexer {
        n_head,
        key_dim,
        block: 1,
        top_k: 128,
        score: CellScore::Weighted,
        norm: IndexNorm::Layer(1e-6),
        query_norm: QueryNorm::Input,
    };
    shape.layers.fill(LayerKind::Attention { indexer: Some(indexer) });
    shape.rotary = vec![false; shape.layers.len()];
    let norm = |weight: &[f32], n: usize| NormTensors {
        weight: weight[..n].to_vec(),
        bias: Some((0..n).map(|i| ((i * 37 % 64) as f32 - 31.5) / 64.0).collect()),
    };
    // Every layer takes the matrices of the next one.
    let mut found: Vec<IndexerTensors<'_>> = Vec::new();
    for layer in &w.layers {
        let MixerTensors::Attention(a) = &layer.mixer else { panic!("a layer without attention") };
        let ffn = layer.ffn.dense();
        found.push(IndexerTensors {
            q: a.v.slice(0..n_head * key_dim),
            k: ffn.gate.slice(0..key_dim),
            q_norm: norm(&layer.ffn_norm, shape.n_embd),
            k_norm: norm(&layer.mixer_norm, key_dim),
            weights: Some(floats(&ffn.up.slice(0..n_head))),
        });
    }
    found.rotate_left(1);
    for (layer, indexer) in w.layers.iter_mut().zip(found) {
        if let MixerTensors::Attention(attention) = &mut layer.mixer {
            attention.indexer = Some(Box::new(indexer));
        }
    }
}

/// `matrix` in F32. Its bytes stay for the life of the process: a description only borrows what the
/// file holds, and this is a few rows of a test's model.
fn floats(matrix: &Matrix<'_>) -> Matrix<'static> {
    let bytes: Vec<u8> = matrix.decode().iter().flat_map(|v| v.to_le_bytes()).collect();
    Matrix::new(GgmlType::F32, matrix.rows(), matrix.cols(), bytes.leak())
}

fn without_norms(w: &mut Tensors<'_>) {
    for layer in &mut w.layers {
        if let MixerTensors::Attention(attention) = &mut layer.mixer {
            (attention.q_norm, attention.k_norm) = (None, None);
        }
    }
}

/// Sliding layers and a global one, as an architecture has them, and with an attention none has
/// yet: without an output gate and without norms of its heads.
fn muse_glimmer_cases() -> Vec<Case> {
    let case = |name, held_to| {
        let file = muse::Shape::kernels().bytes();
        let grouped_picks_within = PICKS_WITHIN;
        Case { name, file, cells: 560, logits_within: 5e-2, grouped_picks_within, held_to }
    };
    let reference = |gguf: &Gguf, tokens: &[u32]| {
        use muse_glimmer::{Config, LogitRows, Reference, SequenceState, Weights};
        let config = Config::from_gguf(gguf).unwrap();
        let weights = Weights::load(gguf, &config).unwrap();
        let mut state = SequenceState::new(&config);
        let window =
            Reference::new(&config, &weights).forward(&mut state, tokens, LogitRows::All).unwrap();
        Trace { logits: rows(&window.logits, config.n_vocab), hidden: window.hidden }
    };
    vec![
        case("sliding and global attention", HeldTo::Architecture(reference)),
        case(
            "sliding and global attention without a gate and norms of the heads",
            HeldTo::Description(bare_heads),
        ),
    ]
}

/// Four blocks at widths the device kernels take (heads of 256 for attention, of 128 for the
/// delta rule), two query heads per KV head: all recurrent, all attention, or in turn, with float
/// matrices, and in turn with matrices of `Q8_0`, whose products read 8-bit activations.
fn qwen35_cases() -> Vec<Case> {
    let made = |name, interval, matrix_type, held_to: Option<HeldTo>| {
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
        let held_to = held_to.unwrap_or(HeldTo::Architecture(reference));
        // NVFP4's prompts are f16 products, its decode kernels round the activations to 8 bits. That
        // rounding is as large for the same values in another type: over eight seeds the picks of
        // groups are up to 0.14 behind in NVFP4, 0.32 in Q8_0 and 0.002 in F32
        // (docs/dev/experiments/nvfp4.md).
        let more = if matrix_type == GgmlType::NVFP4 { 2.0 } else { 1.0 };
        let grouped_picks_within = more * PICKS_WITHIN;
        Case { name, file, cells: 560, logits_within: 1e-1, grouped_picks_within, held_to }
    };
    let case = |name, interval, ty| made(name, interval, ty, None);
    vec![
        case("recurrent", 5, GgmlType::F32),
        made(
            "attention without norms of the heads",
            1,
            GgmlType::F32,
            Some(HeldTo::Description(|_, w| without_norms(w))),
        ),
        case("attention", 1, GgmlType::F32),
        made(
            "attention with an indexer that weighs its heads and scores single cells",
            1,
            GgmlType::F32,
            Some(HeldTo::Description(weighted_single_cells)),
        ),
        made(
            "attention with a weighted indexer of single cells in Q8_0, the weights in F32",
            1,
            GgmlType::Q8_0,
            Some(HeldTo::Description(weighted_single_cells)),
        ),
        case("recurrent and attention", 2, GgmlType::F32),
        case("recurrent and attention in Q8_0", 2, GgmlType::Q8_0),
        // Every matrix with a factor of its own.
        case("recurrent and attention in NVFP4", 2, GgmlType::NVFP4),
    ]
}

/// The dense Qwen4 at sizes the kernels take, and the mixture with its n-gram layer; each with
/// the indexer's blocks of four cells and with blocks of one, which carry nothing.
fn qwen4exp_cases() -> Vec<Case> {
    let case = |name, file, cells, logits_within| {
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
        let held_to = HeldTo::Architecture(reference);
        let grouped_picks_within = PICKS_WITHIN;
        Case { name, file, cells, logits_within, grouped_picks_within, held_to }
    };
    let shape = qwen4::Shape::small_dense_kernels();
    let single = qwen4::Shape { block: 1, ..shape.clone() };
    let single = qwen4::Synthetic { shape: single, ..qwen4::Synthetic::small(8) };
    let dense = qwen4::Synthetic { shape, ..qwen4::Synthetic::small(7) };
    // Two devices that share the layers own half of each layer's experts: more than a step of eight
    // rows can pick, so that a tier smaller than that misses some.
    let mut mixture = qwen4::Synthetic::small_kernels(5);
    mixture.shape.n_expert = 96;
    let mut single_mixture = mixture.clone();
    single_mixture.shape.block = 1;
    // A mixture as llama.cpp's converter makes one: the experts of NVFP4 with a factor each, and
    // the n-gram table in FP8 with its own.
    let nvfp4 = qwen4::Synthetic { lazy_type: Some(GgmlType::F8_E4M3), ..mixture.clone() };
    vec![
        case("streams, a dense part and an indexer", dense.bytes(), 300, 5e-2),
        case("streams, a dense part and an indexer of single cells", single.bytes(), 300, 5e-2),
        case(
            "streams, experts, an indexer and an n-gram layer",
            mixture.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0),
            64,
            0.2,
        ),
        case(
            "streams, experts and an indexer of single cells",
            single_mixture.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0),
            64,
            0.2,
        ),
        case(
            "the same in NVFP4 with factors",
            nvfp4.bytes_with_experts(GgmlType::NVFP4, GgmlType::NVFP4),
            64,
            0.2,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference that reads the description gives what the architectures' own references give
    /// of the models it can run, up to rounding: past a sliding window, with a gate in the
    /// queries' matrix and of its own, with either pairing of the rotation, with post-norms and
    /// without.
    #[test]
    fn the_reference_of_the_description_agrees_with_those_of_the_architectures() {
        let mut compared = 0;
        for (architecture, name) in
            [("qwen35", "attention"), ("muse-glimmer", "sliding and global attention")]
        {
            let case = made_up(architecture).into_iter().find(|case| case.name == name).unwrap();
            let path = std::env::temp_dir()
                .join(format!("ares-reference-{architecture}-{}.gguf", std::process::id()));
            std::fs::write(&path, &case.file).unwrap();
            let gguf = Gguf::open(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let (shape, tensors) = case.describe(&gguf);
            let tokens: Vec<u32> =
                (0..230u32).map(|i| (i * i * 13 + i * 7 + 3) % shape.n_vocab as u32).collect();
            let (want, got) =
                (case.trace(&gguf, &tokens), reference::run(&shape, &tensors, &tokens));
            let rows = |t: &Trace| t.hidden.concat().into_iter().chain(t.logits.concat()).collect();
            let (want, got): (Vec<f32>, Vec<f32>) = (rows(&want), rows(&got));
            assert_eq!(want.len(), got.len());
            for (want, got) in want.iter().zip(&got) {
                assert!(
                    (want - got).abs() <= 1e-5 * want.abs().max(1.0),
                    "{name}: {got} for {want}"
                );
            }
            compared += 1;
        }
        assert_eq!(compared, 2);
    }
}
