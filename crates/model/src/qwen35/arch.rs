//! The `qwen35` builder of the dense pipeline ([`DenseArchitecture`]): how a Qwen3.5 or
//! Qwen3.8 dense file is read (its configuration, shape and tensors by role), and its layer
//! graph, what each half of a layer computes from its normed input. The halves' read and write,
//! the merges and the head are the pipeline's defaults: the RMS norm of the residual stream,
//! the sum into it, the output norm.
//!
//! - A recurrent layer: the projections of the input to the queries, keys and values (one
//!   matrix), the output gate `z`, beta and the decay's input; the convolution and the gated
//!   delta rule over the block's state; the gated norm with `z` (SiLU); the output projection.
//! - An attention layer: the query with its output gate per head, the keys and the values; the
//!   norms of the query and key heads and the rotation; the append to the K/V pool and the
//!   attention gated by the sigmoid of the gate; the output projection.
//! - The feed-forward part: SwiGLU.

use ares_gguf::Gguf;
use ares_gpu::{AttentionShape, Gpu, Stream as _};
use ares_runtime::ModelError;

use crate::dense::arch::{HalfKind, LayerHalf};
use crate::dense::{
    AttentionAt, AttentionW, DenseArchitecture, FfnW, MtpTensors, Part, Phase, RecurrentAt,
    RecurrentW, Shape, StepEnv, Tensors,
};
use crate::qwen35::weights::mtp_of_file;
use crate::qwen35::{Config, Error, Weights};

/// The `qwen35` architecture: Qwen3.5 and Qwen3.8 dense.
#[derive(Clone, Copy, Debug, Default)]
pub struct Architecture;

impl DenseArchitecture for Architecture {
    const NAME: &'static str = "qwen35";
    const MTP_LABEL: &'static str = "qwen35 MTP block";
    type Config = Config;
    type Error = Error;

    fn config(gguf: &Gguf) -> Result<Config, Error> {
        Config::from_gguf(gguf)
    }

    fn shape(config: &Config) -> Shape {
        config.shape()
    }

    fn tensors<'g>(gguf: &'g Gguf, config: &Config) -> Result<Tensors<'g>, Error> {
        Ok(Weights::load(gguf, config)?.into())
    }

    fn mtp_file<'g>(file: &'g Gguf, config: &Config) -> Result<MtpTensors<'g>, Error> {
        Ok(mtp_of_file(file, config)?.into())
    }

    fn enqueue_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        match half.kind {
            HalfKind::Recurrent { weights, state, .. } => recurrent(part, env, weights, state),
            HalfKind::Attention { weights, state, .. } => attend(part, env, weights, state),
            HalfKind::Ffn { weights, .. } => ffn(part, env, weights),
        }
    }
}

fn recurrent<B: Gpu>(
    part: &mut Part<B, Architecture>,
    env: &StepEnv<'_, B>,
    r: &RecurrentW,
    at: RecurrentAt,
) -> Result<(), ModelError> {
    let (stream, n) = (env.stream, env.dims.n_rows);
    let s = part.buffers();
    let shape = r.shape;
    let io = part.recurrent_inputs(env, &at, shape)?;
    let (z, o) = (part.rows(s.w2, shape.value_dim()), part.rows(s.o, shape.value_dim()));
    let q = part.rows(s.q, shape.key_dim());
    // SAFETY: every buffer is scratch of this part sized for the most rows and the widest
    // block, weights in the arena, or the state arena with a slot per sequence (segments
    // checked in `check`); the kept buffers hold `window_rows` rows, which bounds a deferred
    // step.
    unsafe {
        // The products of one input into separate outputs run side by side where the
        // backend can (Vulkan: no barrier between them, `Stream::next_independent`).
        part.product(stream, &r.qkv, n, io.qkv)?;
        stream.next_independent();
        part.product(stream, &r.z, n, z)?;
        stream.next_independent();
        part.product(stream, &r.beta, n, io.beta)?;
        stream.next_independent();
        part.product(stream, &r.alpha, n, io.alpha)?;
        part.mark(stream, Phase::Weights)?;
        part.recurrent_window(env, &at, &io, q, o, r)?;
        part.gated_norm(stream, r, o, z, n)?;
        part.mark(stream, Phase::Layers)?;
        part.product(stream, &r.out, n, part.partial())?;
    }
    part.mark(stream, Phase::Weights)
}

fn attend<B: Gpu>(
    part: &mut Part<B, Architecture>,
    env: &StepEnv<'_, B>,
    a: &AttentionW,
    at: AttentionAt,
) -> Result<(), ModelError> {
    let (stream, n) = (env.stream, env.dims.n_rows);
    let s = part.buffers();
    let hd = at.geo.head_dim;
    let (hq, hkv) = (a.n_head * hd, a.n_kv * hd);
    let (qg, k_raw, v) = (part.rows(s.w1, 2 * hq), part.rows(s.w2, hkv), part.rows(s.v, hkv));
    let (q, gate) = (part.rows(s.q, hq), part.rows(s.kv, hq));
    let (k, o) = (part.rows(s.k, hkv), part.rows(s.o, hq));
    let shape = AttentionShape { n_head: a.n_head, n_kv_head: a.n_kv, head_dim: hd };
    // SAFETY: scratch and weights as in `recurrent`; the tables hold the entries the plan
    // names (the plan was built from their host copy) and the pool the pages those entries
    // name.
    unsafe {
        part.product(stream, &a.q, n, qg)?;
        stream.next_independent();
        part.product(stream, &a.k, n, k_raw)?;
        stream.next_independent();
        part.product(stream, &a.v, n, v)?;
        part.mark(stream, Phase::Weights)?;
        part.attention_prep(env, shape, qg, k_raw, a, q, Some(gate), k)?;
        // The rows of a replay read cells that are cached already and append none.
        let scale = part.attention_scale();
        part.append_and_attend(env, &at, a.n_kv, k, v, q, Some(gate), o, scale)?;
        part.mark(stream, Phase::Attention)?;
        part.prepare_for(stream, o, a.out.n_in, n, &[&a.out])?;
        part.product(stream, &a.out, n, part.partial())?;
    }
    part.mark(stream, Phase::Weights)
}

fn ffn<B: Gpu>(
    part: &mut Part<B, Architecture>,
    env: &StepEnv<'_, B>,
    f: &FfnW,
) -> Result<(), ModelError> {
    let (stream, n) = (env.stream, env.dims.n_rows);
    let s = part.buffers();
    let inner = f.gate.n_out;
    let (gate, up) = (part.rows(s.gate, inner), part.rows(s.up, inner));
    // SAFETY: scratch and weights as in `recurrent`.
    unsafe {
        part.product(stream, &f.gate, n, gate)?;
        stream.next_independent();
        part.product(stream, &f.up, n, up)?;
        part.mark(stream, Phase::Weights)?;
        part.swiglu(stream, gate, up, inner, n, &f.down)?;
        part.mark(stream, Phase::Layers)?;
        part.product(stream, &f.down, n, part.partial())?;
    }
    part.mark(stream, Phase::Weights)
}
