//! The CPU reference of a feed-forward part, by the description alone ([`FeedForward`] and
//! [`FeedForwardTensors`]), whatever architecture it comes from: dense parts and experts of every
//! activation, every kind of router, the way through a narrower width, shared experts with and
//! without a scalar gate. The references that read a description use it (`dense/reference.rs`,
//! [`crate::qwen4exp::Reference::with_feed_forward`]); the architectures' own stay as they are,
//! held to llama.cpp's captures, and this one is held to theirs.
//!
//! It computes in `f64` between the stored values, for clarity and not for speed.

use super::shape::{Experts, FeedForward};
use super::tensors::{ExpertTensors, FeedForwardTensors, FfnTensors, LatentTensors};
use crate::files::Matrix;
use crate::reference::{matmul, rms_scale, sigmoid};
use ares_core::Activation;

/// What a feed-forward part gives of the rows of a sequence.
#[derive(Clone, Debug, Default)]
pub struct FeedForwardTrace {
    /// The part's output, `n_embd` values a row.
    pub out: Vec<f32>,
    /// Per row the experts it picked with their weights, the first choice first; empty without
    /// experts.
    pub picks: Vec<Vec<(u32, f32)>>,
}

/// The part `w` of the kind `ff` over `n` rows: the dense part or the shared expert reads
/// `x`, the router and the routed experts read `routed` (the same rows in every model whose
/// halves have one input).
///
/// # Panics
///
/// Panics for tensors that are not those of `ff`
/// ([`Tensors::check_feed_forward`](super::Tensors::check_feed_forward)), and for a layer without
/// a feed-forward part, which has no output.
pub fn feed_forward(
    ff: &FeedForward,
    w: &FeedForwardTensors<'_>,
    x: &[f32],
    routed: &[f32],
    n: usize,
    eps: f32,
) -> FeedForwardTrace {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    match (ff, w) {
        (FeedForward::Dense { activation, .. }, FeedForwardTensors::Dense(w)) => {
            FeedForwardTrace { out: dense(*activation, w, x, n, threads), picks: Vec::new() }
        }
        (FeedForward::Experts(e), FeedForwardTensors::Experts(w)) => {
            experts(e, w, x, routed, n, eps, threads)
        }
        _ => panic!("no feed-forward part of {ff:?}"),
    }
}

/// `down act(gate x, up x)`.
fn dense(
    activation: Activation,
    w: &FfnTensors<'_>,
    x: &[f32],
    n: usize,
    threads: usize,
) -> Vec<f32> {
    let up = matmul(threads, &w.up, x, n);
    let gate = w.gate.as_ref().map(|gate| matmul(threads, gate, x, n));
    matmul(threads, &w.down, &hidden(activation, gate.as_deref(), &up), n)
}

/// The hidden values of the products with a gate matrix, where there is one, and with up.
fn hidden(activation: Activation, gate: Option<&[f32]>, up: &[f32]) -> Vec<f32> {
    let wide = |v: &[f32]| v.iter().map(|v| f64::from(*v)).collect::<Vec<f64>>();
    let values = match gate {
        Some(gate) => activation.hidden(&wide(gate), &wide(up)),
        None => activation.hidden(&wide(up), &[]),
    };
    values.into_iter().map(|v| v as f32).collect()
}

fn experts(
    e: &Experts,
    w: &ExpertTensors<'_>,
    x: &[f32],
    routed: &[f32],
    n: usize,
    eps: f32,
    threads: usize,
) -> FeedForwardTrace {
    let logits = matmul(threads, &w.router, routed, n);
    let picks: Vec<Vec<(u32, f32)>> = logits
        .chunks_exact(e.count)
        .map(|logits| {
            let scores = e.router.scores(logits);
            let choices = e.router.choices(logits, &scores, w.router_bias.as_deref());
            e.router.picks(&scores, &choices, e.used)
        })
        .collect();
    let input = match &w.latent {
        Some(LatentTensors { down, .. }) => matmul(threads, down, routed, n),
        None => routed.to_vec(),
    };
    let mut sum = vec![0.0f64; n * e.width];
    for (row, picks) in picks.iter().enumerate() {
        let x = &input[row * e.width..(row + 1) * e.width];
        for (expert, weight) in picks {
            let of = |m: &Matrix<'_>, x: &[f32]| matmul(threads, m, x, 1);
            let expert = *expert as usize;
            let gate = w.gate.as_ref().map(|gate| of(&gate.expert(expert), x));
            let h = hidden(e.activation, gate.as_deref(), &of(&w.up.expert(expert), x));
            let y = of(&w.down.expert(expert), &h);
            for (sum, y) in sum[row * e.width..].iter_mut().zip(&y) {
                *sum += f64::from(*weight) * f64::from(*y);
            }
        }
    }
    let mut out: Vec<f32> = sum.iter().map(|v| *v as f32).collect();
    if let Some(LatentTensors { norm, up, .. }) = &w.latent {
        for row in out.chunks_exact_mut(e.width) {
            let scale = rms_scale(row, eps);
            let normed = |(v, w): (&mut f32, &f32)| {
                *v = (f64::from(*v) * scale * f64::from(*w)) as f32;
            };
            row.iter_mut().zip(norm).for_each(normed);
        }
        out = matmul(threads, up, &out, n);
    }
    let shared = dense(e.shared_activation, &w.shared.ffn, x, n, threads);
    let n_embd = x.len() / n;
    for (row, out) in out.chunks_exact_mut(n_embd).enumerate() {
        let at = row * n_embd..(row + 1) * n_embd;
        let scale = w.shared.scale.as_ref().map_or(1.0, |scale| {
            let dot = |(w, x): (&f32, &f32)| f64::from(*w) * f64::from(*x);
            sigmoid(scale.iter().zip(&x[at.clone()]).map(dot).sum())
        });
        for (out, shared) in out.iter_mut().zip(&shared[at]) {
            *out = (f64::from(*out) + scale * f64::from(*shared)) as f32;
        }
    }
    FeedForwardTrace { out, picks }
}
