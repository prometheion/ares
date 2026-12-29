//! The made-up models of an architecture for the suites of the pipelines: small files that cover
//! each kind of layer it has, each with the CPU reference it is held to.

use ares_core::{Activation, BiasOn, GgmlType, RouterForm, Score};
use ares_gguf::Gguf;
use ares_gpu::IndexNorm;

use super::{muse_glimmer as muse, qwen4exp as qwen4};
use crate::architectures::Architecture;
use crate::dense::reference::{self, Trace};
use crate::files::Matrix;
use crate::pipeline::shape::{CellScore, FeedForward, Indexer, QueryNorm};
use crate::pipeline::{
    FeedForwardTensors, GateTensors, IndexerTensors, LatentTensors, LayerKind, MixerTensors,
    NormTensors, Shape, Tensors,
};
use crate::{architectures, muse_glimmer, nemochonk, qwen4exp, qwen35};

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
    /// How far the residual behind a layer that runs by itself may be from the reference's, relative,
    /// for the row in the middle.
    pub layers_within: f64,
    /// How far behind the best token of the reference, in parts of its logits' RMS, a pick may be
    /// where a prompt's step is handed over in groups of eight rows, which the decode kernels take.
    pub grouped_picks_within: f64,
    /// Whether the logits say nothing of a pipeline that rounds activations to eight bits: a model
    /// of random weights can spread such a rounding so far that the reference itself, with it, has
    /// other tokens in every third row. Its layers are held to the reference one by one.
    pub by_layers_alone: bool,
    held_to: HeldTo,
}

/// What a case is held to.
#[derive(Clone, Copy, Debug)]
enum HeldTo {
    /// The reference of its architecture.
    Architecture(fn(&Gguf, &[u32]) -> Trace),
    /// A reference that reads the description, for a model no file of an architecture describes:
    /// the description of the file with a change, and of a mixture the architecture that makes it.
    Description {
        change: fn(&mut Shape, &mut Tensors<'_>),
        run: Described,
        row: Option<&'static Architecture>,
    },
}

/// A row for the files of `qwen4exp` whose description `$change` changes.
macro_rules! changed {
    ($change:path) => {
        Architecture {
            name: qwen4exp::config::ARCHITECTURE,
            block: None,
            shape: |gguf| Ok(described(gguf, $change).0),
            tensors: |gguf| Ok(described(gguf, $change).1),
        }
    };
}

static CLAMPED: Architecture = changed!(clamped_experts);
static NARROW: Architecture = changed!(narrow_experts);
/// Mistral 5 Nano, which has no row in the table yet: what its load still lacks is not the
/// pipeline's (`docs/dev/architecture/recurrent-kinds.md`).
static NEMOCHONK: Architecture = Architecture {
    name: nemochonk::config::ARCHITECTURE,
    block: None,
    shape: |gguf| Ok(nemochonk::Config::from_gguf(gguf).map_err(architectures::Error::of)?.shape()),
    tensors: |gguf| {
        let config = nemochonk::Config::from_gguf(gguf).map_err(architectures::Error::of)?;
        let weights = nemochonk::Weights::load(gguf, &config);
        Ok(weights.map_err(architectures::Error::of)?.into())
    },
};

/// The description of the model whose file is open as `gguf`, with `change`.
fn described<'g>(gguf: &'g Gguf, change: fn(&mut Shape, &mut Tensors<'_>)) -> (Shape, Tensors<'g>) {
    let architecture = architectures::of(gguf).unwrap();
    let mut shape = (architecture.shape)(gguf).unwrap();
    let mut tensors = (architecture.tensors)(gguf).unwrap();
    change(&mut shape, &mut tensors);
    (shape, tensors)
}

/// A reference of the description of the model in a file, given beside it.
type Described = fn(&Gguf, &Shape, &Tensors<'_>, &[u32]) -> Trace;

/// The reference of the dense pipeline's parts ([`reference::run`]).
fn by_description(_: &Gguf, c: &Shape, w: &Tensors<'_>, tokens: &[u32]) -> Trace {
    reference::run(c, w, tokens)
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
        match self.held_to {
            HeldTo::Architecture(_) => described(gguf, |_, _| {}),
            HeldTo::Description { row: Some(row), .. } => {
                ((row.shape)(gguf).unwrap(), (row.tensors)(gguf).unwrap())
            }
            HeldTo::Description { change, .. } => described(gguf, change),
        }
    }

    /// The architecture as the pipelines read the model of the file: the row of the table, or one
    /// that changes what it gives.
    pub fn architecture(&self, gguf: &Gguf) -> &'static Architecture {
        match self.held_to {
            HeldTo::Architecture(_) => architectures::of(gguf).unwrap(),
            HeldTo::Description { row, .. } => row.expect("a mixture's case has a row of its own"),
        }
    }

    /// What the CPU reference computes of `tokens` with the model whose file is open as `gguf`.
    pub fn trace(&self, gguf: &Gguf, tokens: &[u32]) -> Trace {
        match self.held_to {
            HeldTo::Architecture(run) => run(gguf, tokens),
            HeldTo::Description { run, .. } => {
                let (shape, tensors) = self.describe(gguf);
                run(gguf, &shape, &tensors, tokens)
            }
        }
    }
}

/// [`Case::layers_within`] for most models: the rounding of a layer's activations to eight bits.
const LAYERS_WITHIN: f64 = 1e-2;

/// How far behind the best token of the reference a pick may be ([`Case::grouped_picks_within`]) in
/// whole steps, and for most models in groups.
pub const PICKS_WITHIN: f64 = 0.13;

/// The made-up models of `architecture`, by its name in the table
/// ([`crate::architectures::ARCHITECTURES`]), and those of `nemochonk`, which has no row there yet
/// and is run by the description of its file. An architecture without any fails the suites.
pub fn made_up(architecture: &str) -> Vec<Case> {
    match architecture {
        qwen35::config::ARCHITECTURE => qwen35_cases(),
        qwen4exp::config::ARCHITECTURE => qwen4exp_cases(),
        muse_glimmer::config::ARCHITECTURE => muse_glimmer_cases(),
        nemochonk::config::ARCHITECTURE => nemochonk_cases(),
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
            k: ffn.gate.as_ref().expect("a gate matrix").slice(0..key_dim),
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
        Case {
            name,
            file,
            cells: 560,
            logits_within: 5e-2,
            layers_within: LAYERS_WITHIN,
            grouped_picks_within,
            by_layers_alone: false,
            held_to,
        }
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
            HeldTo::Description { change: bare_heads, run: by_description, row: None },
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
        Case {
            name,
            file,
            cells: 560,
            logits_within: 1e-1,
            layers_within: LAYERS_WITHIN,
            grouped_picks_within,
            by_layers_alone: false,
            held_to,
        }
    };
    let case = |name, interval, ty| made(name, interval, ty, None);
    vec![
        case("recurrent", 5, GgmlType::F32),
        made(
            "attention without norms of the heads",
            1,
            GgmlType::F32,
            Some(HeldTo::Description {
                change: |_, w| without_norms(w),
                run: by_description,
                row: None,
            }),
        ),
        case("attention", 1, GgmlType::F32),
        made(
            "attention with an indexer that weighs its heads and scores single cells",
            1,
            GgmlType::F32,
            Some(HeldTo::Description {
                change: weighted_single_cells,
                run: by_description,
                row: None,
            }),
        ),
        made(
            "attention with a weighted indexer of single cells in Q8_0, the weights in F32",
            1,
            GgmlType::Q8_0,
            Some(HeldTo::Description {
                change: weighted_single_cells,
                run: by_description,
                row: None,
            }),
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
        Case {
            name,
            file,
            cells,
            logits_within,
            layers_within: LAYERS_WITHIN,
            grouped_picks_within,
            by_layers_alone: false,
            held_to,
        }
    };
    let shape = qwen4::Shape::small_dense_kernels();
    let single = qwen4::Shape { block: 1, ..shape.clone() };
    let single = qwen4::Synthetic { shape: single, ..qwen4::Synthetic::small(8) };
    let dense = qwen4::Synthetic { shape, ..qwen4::Synthetic::small(7) };
    // Two devices that share the layers own half of each layer's experts: more than a step of eight
    // rows can pick, so that a tier smaller than that misses some.
    let mut mixture = qwen4::Synthetic::small_kernels(5);
    mixture.shape.n_expert = 96;
    // The matrices of experts of 128 values in and 256 inside, and of the projections around them,
    // are those of this file read with other sides ([`narrow_experts`]).
    let mut narrow = mixture.clone();
    (narrow.shape.expert_ff, narrow.shape.shared_ff) = (128, 128);
    let experts = mixture.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0);
    let mut single_mixture = mixture.clone();
    single_mixture.shape.block = 1;
    // A mixture as llama.cpp's converter makes one: the experts of NVFP4 with a factor each, and
    // the n-gram table in FP8 with its own.
    let nvfp4 = qwen4::Synthetic { lazy_type: Some(GgmlType::F8_E4M3), ..mixture.clone() };
    vec![
        case("streams, a dense part and an indexer", dense.bytes(), 300, 5e-2),
        case("streams, a dense part and an indexer of single cells", single.bytes(), 300, 5e-2),
        case("streams, experts, an indexer and an n-gram layer", experts, 64, 0.2),
        Case {
            name: "a root of softplus with a bias, clamps, no scalar gate",
            // Large enough that the slots of the experts can lend a step's scratch.
            file: mixture.bytes_with_experts(GgmlType::BF16, GgmlType::Q4_0),
            cells: 64,
            logits_within: 0.3,
            layers_within: LAYERS_WITHIN,
            grouped_picks_within: PICKS_WITHIN,
            by_layers_alone: false,
            held_to: HeldTo::Description {
                change: clamped_experts,
                run: by_parts,
                row: Some(&CLAMPED),
            },
        },
        Case {
            name: "a sigmoid with a bias, narrow experts of two matrices, layers without experts",
            file: narrow.bytes_with_experts(GgmlType::Q8_0, GgmlType::Q8_0),
            cells: 64,
            logits_within: 0.3,
            layers_within: LAYERS_WITHIN,
            grouped_picks_within: PICKS_WITHIN,
            by_layers_alone: false,
            held_to: HeldTo::Description {
                change: narrow_experts,
                run: by_parts,
                row: Some(&NARROW),
            },
        },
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

/// Mistral 5 Nano with every kind of layer it has, all sizes different: delta products, sparse
/// attention without a rotation, streams that constants mix, a router and experts that read them in
/// front of the mixer. Once with every matrix but the experts' in F32, whose products round nothing,
/// and once in the types of the published files, with queries, keys and values of three types.
fn nemochonk_cases() -> Vec<Case> {
    use nemochonk::synthetic::{Holds, Shape, Synthetic, Types};
    let run = |gguf: &Gguf, _: &crate::pipeline::Shape, _: &Tensors<'_>, tokens: &[u32]| {
        use nemochonk::{Config, LogitRows, Reference, SequenceState, Weights};
        let config = Config::from_gguf(gguf).unwrap();
        let weights = Weights::load(gguf, &config).unwrap();
        let mut state = SequenceState::new(&config);
        let window =
            Reference::new(&config, &weights).forward(&mut state, tokens, LogitRows::All).unwrap();
        Trace { logits: rows(&window.logits, config.n_vocab), hidden: window.residual }
    };
    let case = |name, types, layers_within, by_layers_alone| Case {
        name,
        file: Synthetic { shape: Shape::kernels(), seed: 8, types }.bytes(Holds::Model),
        cells: 64,
        logits_within: 0.2,
        layers_within,
        grouped_picks_within: PICKS_WITHIN,
        by_layers_alone,
        held_to: HeldTo::Description { change: |_, _| {}, run, row: Some(&NEMOCHONK) },
    };
    vec![
        case(
            "delta products, streams mixed by constants, experts that read before the mixer",
            Types::FloatsAndExperts,
            LAYERS_WITHIN,
            false,
        ),
        // Squared activations double what the rounding of their input is; over eight seeds the
        // reference with llama.cpp's rounding is 0.23 to 0.41 off in the middle row, with the same
        // token in 25 to 42 of 64 (measured 2026-12-29).
        case("the same with matrices of several quantized types", Types::Mixed, 2.5e-2, true),
    ]
}

/// The reference of `qwen4exp` with the feed-forward parts of the description.
fn by_parts(gguf: &Gguf, c: &Shape, w: &Tensors<'_>, tokens: &[u32]) -> Trace {
    use qwen4exp::{Config, LogitRows, Reference, SequenceState, Weights};
    let config = Config::from_gguf(gguf).unwrap();
    let weights = Weights::load(gguf, &config).unwrap();
    let mut state = SequenceState::new(&config);
    let window = Reference::new(&config, &weights)
        .with_feed_forward(c, w)
        .forward(&mut state, tokens, LogitRows::All)
        .unwrap();
    Trace { logits: rows(&window.logits, config.n_vocab), hidden: window.residual }
}

/// A bias for the choice of `count` experts of layer `layer`, from 0 to `largest` and another for
/// each expert (scores near their largest value are equal to a device's rounding); expert 5 has
/// `favour` more, enough that nearly every row picks it.
fn router_bias(count: usize, layer: usize, largest: f32, favour: f32) -> Vec<f32> {
    let spread = |e: usize| ((e * 37 + layer * 11) % 97) as f32 / 96.0 * largest;
    (0..count).map(|e| spread(e) + if e == 5 { favour } else { 0.0 }).collect()
}

/// The feed-forward parts of DeepSeek-V4.1-Flash in kind: the root of softplus as the router's
/// score, with a bias on it for the choice alone and weights that add up to 1.5; clamps in the
/// routed and the shared experts, so tight that they cut many values; a shared expert that is
/// added as it is.
fn clamped_experts(c: &mut Shape, w: &mut Tensors<'_>) {
    for (i, (ff, layer)) in c.ff.iter_mut().zip(&mut w.layers).enumerate() {
        let (FeedForward::Experts(e), FeedForwardTensors::Experts(moe)) = (ff, &mut layer.ffn)
        else {
            panic!("a layer of the file without experts");
        };
        e.router = RouterForm {
            score: Score::SqrtSoftplus,
            bias_on: BiasOn::Score,
            scale: 1.5,
            floor: 1e-20,
        };
        e.activation = Activation::SwiGlu { clamp: Some(1.0) };
        e.shared_activation = Activation::SwiGlu { clamp: Some(0.7) };
        moe.router_bias = Some(router_bias(e.count, i, 0.5, 2.0));
        moe.shared.scale = None;
    }
}

/// The feed-forward parts of Mistral 5 Nano in kind: a sigmoid as the router's score, with a bias
/// on it for the choice alone; experts of two matrices with a squared ReLU that bends, half as wide
/// as the model between two projections and behind a norm of their sum; shared experts and a dense
/// part of the same activation, which are added as they are. The first and the last layer have
/// the dense part, the second and the fifth nothing behind their mixers: two layers without
/// experts in a row in front, and one at the model's end.
fn narrow_experts(c: &mut Shape, w: &mut Tensors<'_>) {
    let activation = Activation::SquaredRelu { bound: 1.5 };
    for (i, (ff, layer)) in c.ff.iter_mut().zip(&mut w.layers).enumerate() {
        let (FeedForward::Experts(e), FeedForwardTensors::Experts(moe)) =
            (&mut *ff, &mut layer.ffn)
        else {
            panic!("a layer of the file without experts");
        };
        let latent_down = moe.shared.ffn.gate.take().expect("a gate matrix");
        moe.shared.scale = None;
        match i {
            0 | 7 => {
                *ff = FeedForward::Dense { ff: e.shared_ff, activation };
                layer.ffn = FeedForwardTensors::Dense(moe.shared.ffn.clone());
                continue;
            }
            1 | 4 => {
                *ff = FeedForward::None;
                layer.ffn = FeedForwardTensors::None;
                layer.streams.as_mut().expect("stream mixers").ffn = None;
                continue;
            }
            _ => {}
        }
        (e.width, e.ff) = (e.ff, e.width);
        e.router =
            RouterForm { score: Score::Sigmoid, bias_on: BiasOn::Score, scale: 3.16, floor: 1e-20 };
        (e.activation, e.shared_activation) = (activation, activation);
        moe.router_bias = Some(router_bias(e.count, i, 0.5, 1.0));
        let gate = moe.gate.take().expect("gate matrices");
        moe.latent = Some(LatentTensors {
            down: latent_down,
            // So small that the model spreads a rounding no further than Qwen4's
            // (docs/dev/experiments/expert-kinds.md); eight times as large, a five hundredth of
            // noise behind each layer moves a row by two thirds.
            norm: (0..e.width).map(|v| (3 + v % 7) as f32 / 48.0).collect(),
            up: gate.expert(i).with_sides(e.ff, e.width),
        });
        moe.up = moe.up.with_sides(e.ff, e.width);
        moe.down = moe.down.with_sides(e.width, e.ff);
    }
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

    /// What a described mixture has that Qwen4 has not changes what it computes: without the
    /// router's bias, or with an activation that cuts nothing, the residual behind the first layer
    /// with experts, which nothing before it changed, is another by more than the pipeline's rows
    /// may be off (`every_layer_by_itself_matches_the_reference` in `tests/mixture_pipeline.rs`).
    /// A case whose values never met a clamp would test none.
    #[test]
    fn the_parts_of_a_described_mixture_decide_something() {
        fn change(w: &mut FeedForwardTensors<'_>, ff: &mut FeedForward, what: &str) {
            let (FeedForward::Experts(e), FeedForwardTensors::Experts(moe)) = (ff, w) else {
                return;
            };
            match what {
                "bias" => moe.router_bias = None,
                "routed" => e.activation = without_bound(e.activation),
                _ => e.shared_activation = without_bound(e.shared_activation),
            }
        }
        fn without_bound(activation: Activation) -> Activation {
            match activation {
                Activation::SwiGlu { .. } => Activation::PLAIN,
                Activation::SquaredRelu { .. } => Activation::SquaredRelu { bound: 1e6 },
            }
        }
        let described = qwen4exp_cases().into_iter().filter(|case| !case.is_its_file());
        for (at, case) in described.enumerate() {
            let path = std::env::temp_dir()
                .join(format!("ares-described-{at}-{}.gguf", std::process::id()));
            std::fs::write(&path, &case.file).unwrap();
            let gguf = Gguf::open(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let (shape, tensors) = case.describe(&gguf);
            tensors.check_feed_forward(&shape).unwrap();
            let tokens: Vec<u32> = (0..24u32).map(|i| (i * i * 13 + 3) % 96).collect();
            let first = shape.moe_layers(0..shape.n_layer()).next().unwrap();
            let behind = |c: &Shape, w: &Tensors<'_>| {
                by_parts(&gguf, c, w, &tokens).hidden.swap_remove(first)
            };
            let want = behind(&shape, &tensors);
            for what in ["bias", "routed", "shared"] {
                let (mut shape, mut tensors) = (shape.clone(), tensors.clone());
                for (ff, layer) in shape.ff.iter_mut().zip(&mut tensors.layers) {
                    change(&mut layer.ffn, ff, what);
                }
                let got = behind(&shape, &tensors);
                let square = |v: &mut dyn Iterator<Item = f32>| v.map(|v| v * v).sum::<f32>();
                let off = square(&mut got.iter().zip(&want).map(|(g, w)| g - w));
                let off = (off / square(&mut want.iter().copied())).sqrt();
                println!("RES {}: without its {what} a layer is {off:.3} off", case.name);
                assert!(off > 2e-2, "{}: {what}: {off}", case.name);
            }
        }
    }
}
