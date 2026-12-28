//! The CPU reference that reads the description: [`Shape`] and [`Tensors`] alone, whatever
//! architecture they come from, so that a part of the pipeline can be held to it in a model no
//! file of an architecture describes. It runs what is written here and refuses the rest by name:
//! attention layers over every cell, a sliding window or the cells an indexer picks (scores with
//! a weight for each head or without, either norm, of the query heads or of their input), with an
//! output gate in the queries' matrix, of its own or none, with norms of the query and key heads
//! or without, rotated or not, post-norms, SwiGLU, one residual stream. New parts of the pipeline
//! are added here; the references of the architectures stay as they are, held to llama.cpp's
//! captures.
//!
//! It computes a sequence from its first token on, in `f64` between the stored values, for
//! clarity and not for speed.

use ares_gpu::IndexNorm;

use crate::pipeline::Shape;
use crate::pipeline::shape::{CellScore, Indexer, QueryNorm};
use crate::pipeline::tensors::{
    AttentionTensors, GateTensors, IndexerTensors, LayerTensors, MixerTensors, NormTensors, Tensors,
};
use crate::reference::{attend, matmul, rms_scale, sigmoid, silu};

/// What the reference computes of a sequence.
#[derive(Clone, Debug)]
pub struct Trace {
    /// The residual after every layer (every stream of it), row after row.
    pub hidden: Vec<Vec<f32>>,
    /// The logits of every row.
    pub logits: Vec<Vec<f32>>,
}

/// Runs `tokens` as a sequence of their own.
///
/// # Panics
///
/// Panics with its name for a part this reference does not have.
pub fn run(c: &Shape, w: &Tensors<'_>, tokens: &[u32]) -> Trace {
    assert_eq!(c.n_stream, 1, "the reference has no residual of several streams");
    assert!(c.attention.rope.yarn.is_none(), "the reference has no scaled positions");
    let d = c.n_embd;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut x = vec![0.0f32; tokens.len() * d];
    for (row, token) in x.chunks_exact_mut(d).zip(tokens) {
        w.embedding.decode_row(*token as usize, row);
    }
    if c.embedding_norm {
        x = normed(&x, d, None, c.rms_eps);
    }
    let mut hidden = Vec::new();
    for (i, layer) in w.layers.iter().enumerate() {
        let MixerTensors::Attention(attention) = &layer.mixer else {
            panic!("the reference has no recurrent layer");
        };
        let input = normed(&x, d, Some(&layer.mixer_norm), c.rms_eps);
        let mixed = attention_half(c, i, attention, &input, threads);
        add(&mut x, &mixed, layer.post_mixer_norm.as_deref(), c);
        let input = normed(&x, d, Some(&layer.ffn_norm), c.rms_eps);
        let ffn = ffn_half(layer, &input, tokens.len(), threads);
        add(&mut x, &ffn, layer.post_ffn_norm.as_deref(), c);
        hidden.push(x.clone());
    }
    let last = normed(&x, d, Some(&w.output_norm), c.rms_eps);
    let mut logits = matmul(threads, w.head(), &last, tokens.len());
    for v in &mut logits {
        let scaled = f64::from(*v) * f64::from(c.logit_scale.unwrap_or(1.0));
        *v = match c.logit_softcap.map(f64::from) {
            Some(cap) => (cap * (scaled / cap).tanh()) as f32,
            None => scaled as f32,
        };
    }
    let logits = logits.chunks_exact(c.n_vocab).map(<[f32]>::to_vec).collect();
    Trace { hidden, logits }
}

/// The RMS norm of every `width` values of `x`.
fn normed(x: &[f32], width: usize, weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let row = |row: &[f32]| {
        let scale = rms_scale(row, eps);
        let of = |i: usize| weight.map_or(1.0, |w| f64::from(w[i]));
        row.iter().enumerate().map(|(i, v)| (f64::from(*v) * scale * of(i)) as f32).collect()
    };
    x.chunks_exact(width).flat_map(|r| -> Vec<f32> { row(r) }).collect()
}

/// A half's output into the residual, behind its post-norm where it has one.
fn add(x: &mut [f32], half: &[f32], post: Option<&[f32]>, c: &Shape) {
    let half = match post {
        Some(_) => &normed(half, c.n_embd, post, c.post_norm_eps)[..],
        None => half,
    };
    x.iter_mut().zip(half).for_each(|(x, y)| *x = (f64::from(*x) + f64::from(*y)) as f32);
}

fn ffn_half(layer: &LayerTensors<'_>, x: &[f32], n: usize, threads: usize) -> Vec<f32> {
    let ffn = layer.ffn.dense();
    let gate = matmul(threads, &ffn.gate, x, n);
    let up = matmul(threads, &ffn.up, x, n);
    let product = |(g, u): (&f32, &f32)| (silu(f64::from(*g)) * f64::from(*u)) as f32;
    let act: Vec<f32> = gate.iter().zip(&up).map(product).collect();
    matmul(threads, &ffn.down, &act, n)
}

fn attention_half(
    c: &Shape,
    layer: usize,
    a: &AttentionTensors<'_>,
    x: &[f32],
    threads: usize,
) -> Vec<f32> {
    let (hd, n_head, n_kv) = (c.attention.head_dim, c.attention.n_head, c.attention.n_head_kv);
    let n = x.len() / c.n_embd;
    // Every head's queries, and its gate where the attention has one.
    let q = matmul(threads, &a.q, x, n);
    let (q, gate): (Vec<f32>, Option<Vec<f32>>) = match &a.gate {
        GateTensors::InQuery => {
            let part = |at: usize| {
                q.chunks_exact(2 * hd).flat_map(|head| head[at..at + hd].to_vec()).collect()
            };
            (part(0), Some(part(hd)))
        }
        GateTensors::Own(gate) => (q, Some(matmul(threads, gate, x, n))),
        GateTensors::None => (q, None),
    };
    let heads = |raw: Vec<f32>, norm: Option<&[f32]>, per_row: usize| {
        let mut heads = match norm {
            Some(_) => normed(&raw, hd, norm, c.rms_eps),
            None => raw,
        };
        if c.rotates(layer) {
            for (i, head) in heads.chunks_exact_mut(hd).enumerate() {
                rotate(c, head, i / per_row);
            }
        }
        heads
    };
    let q = heads(q, a.q_norm.as_deref(), n_head);
    let k = heads(matmul(threads, &a.k, x, n), a.k_norm.as_deref(), n_kv);
    let v = matmul(threads, &a.v, x, n);
    // The cells a row reads: those an indexer picks, or all of its window.
    let picked = match (c.indexer(layer), &a.indexer) {
        (Some(ix), Some(w)) => Some(picks(c, layer, &ix, w, x, threads)),
        (None, None) => None,
        _ => panic!("layer {layer}: an indexer in one half of the description alone"),
    };
    let mut mixed = Vec::with_capacity(q.len());
    for (i, q) in q.chunks_exact(hd).enumerate() {
        let (row, kv) = (i / n_head, i % n_head / (n_head / n_kv));
        let first = c.window(layer).map_or(0, |window| (row + 1).saturating_sub(window));
        let cell = |values: &'_ [f32], j: usize| -> std::ops::Range<usize> {
            debug_assert_eq!(values.len(), n * n_kv * hd);
            let at = (j * n_kv + kv) * hd;
            at..at + hd
        };
        let of = |j: usize| (&k[cell(&k, j)], &v[cell(&v, j)]);
        let sum = match &picked {
            Some(picked) => attend(q, picked[row].iter().map(|j| of(*j as usize))),
            None => attend(q, (first..=row).map(of)),
        };
        mixed.extend(sum.iter().enumerate().map(|(at, y)| {
            let gate = gate.as_ref().map_or(1.0, |gate| sigmoid(f64::from(gate[i * hd + at])));
            (y * gate) as f32
        }));
    }
    matmul(threads, &a.out, &mixed, n)
}

/// The norm of every `width` values of `x` as an indexer has it.
fn index_normed(x: &[f32], width: usize, w: &NormTensors, norm: IndexNorm) -> Vec<f32> {
    let IndexNorm::Layer(eps) = norm else {
        return normed(x, width, Some(&w.weight), norm.eps());
    };
    let bias = w.bias.as_ref().expect("a layer norm has a bias");
    let row = |row: &[f32]| -> Vec<f32> {
        let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / width as f64;
        let less: Vec<f64> = row.iter().map(|v| f64::from(*v) - mean).collect();
        let variance = less.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let scale = 1.0 / (variance + f64::from(eps)).sqrt();
        let of = |i: usize| less[i] * scale * f64::from(w.weight[i]) + f64::from(bias[i]);
        (0..width).map(|i| of(i) as f32).collect()
    };
    x.chunks_exact(width).flat_map(row).collect()
}

/// The score of a block with the pooled key `key` for a row with the queries `u`, a head after the
/// other: the sum over the heads of what is above zero of each one's product, times the head's
/// weight where the indexer weighs them.
fn block_score(u: &[f32], weights: Option<&[f32]>, key: &[f64]) -> f32 {
    let parts = u.chunks_exact(key.len()).enumerate().map(|(e, head)| {
        let dot: f64 = head.iter().zip(key).map(|(a, b)| f64::from(*a) * b).sum();
        weights.map_or(1.0, |w| f64::from(w[e])) * dot.max(0.0)
    });
    parts.sum::<f64>() as f32
}

/// The blocks by their scores, the best first and of equal ones the lower: a stable sort by value,
/// for which -0 and 0 are the same.
fn by_score(scores: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).expect("a score is a number"));
    order
}

/// The cells every row of `x` reads, as the indexer of layer `layer` picks them: all it sees up
/// to the dense limit, and past it the newest cells of the unfinished block and those of the
/// blocks of the best scores, the lower of equal ones first.
fn picks(
    c: &Shape,
    layer: usize,
    ix: &Indexer,
    w: &IndexerTensors<'_>,
    x: &[f32],
    threads: usize,
) -> Vec<Vec<u32>> {
    let (n, id) = (x.len() / c.n_embd, ix.key_dim);
    let turned = |mut heads: Vec<f32>, position: &dyn Fn(usize) -> usize| {
        if c.rotates(layer) {
            for (i, head) in heads.chunks_exact_mut(id).enumerate() {
                rotate(c, head, position(i));
            }
        }
        heads
    };
    let u = match ix.query_norm {
        QueryNorm::Heads => {
            let heads = index_normed(&matmul(threads, &w.q, x, n), id, &w.q_norm, ix.norm);
            turned(heads, &|i| i / ix.n_head)
        }
        QueryNorm::Input => {
            matmul(threads, &w.q, &index_normed(x, c.n_embd, &w.q_norm, ix.norm), n)
        }
        QueryNorm::None => matmul(threads, &w.q, x, n),
    };
    let weights = w.weights.as_ref().map(|m| matmul(threads, m, x, n));
    assert_eq!(weights.is_some(), ix.score == CellScore::Weighted, "layer {layer}");
    let raw = matmul(threads, &w.k, x, n);
    let pooled: Vec<f32> = raw
        .chunks_exact(id * ix.block)
        .flat_map(|cells| {
            (0..id).map(move |i| {
                let sum: f64 = cells.iter().skip(i).step_by(id).map(|v| f64::from(*v)).sum();
                (sum / ix.block as f64) as f32
            })
        })
        .collect();
    let keys = turned(index_normed(&pooled, id, &w.k_norm, ix.norm), &|block| block * ix.block);
    let keys: Vec<Vec<f64>> =
        keys.chunks_exact(id).map(|key| key.iter().map(|v| f64::from(*v)).collect()).collect();
    let score = |row: usize, key: &[f64]| -> f32 {
        let weights = weights.as_ref().map(|w| &w[row * ix.n_head..][..ix.n_head]);
        block_score(&u[row * ix.n_head * id..][..ix.n_head * id], weights, key)
    };
    let read = |row: usize| -> Vec<u32> {
        let (seen, limit) = (row + 1, ix.dense_limit());
        if seen <= limit {
            return (0..seen as u32).collect();
        }
        let blocks = seen / ix.block;
        let scores: Vec<f32> = keys[..blocks].iter().map(|key| score(row, key)).collect();
        let order = by_score(&scores);
        let best = order.iter().flat_map(|&block| block * ix.block..(block + 1) * ix.block);
        let mut cells: Vec<u32> =
            (blocks * ix.block..seen).chain(best).take(limit).map(|cell| cell as u32).collect();
        cells.sort_unstable();
        cells
    };
    (0..n).map(read).collect()
}

/// Turns the rotated values of a head by a text's `position`.
fn rotate(c: &Shape, head: &mut [f32], position: usize) {
    let rope = &c.attention.rope;
    let (half, sections) = (rope.dim / 2, rope.sections);
    for p in 0..half {
        let (i, j) = if rope.normal { (2 * p, 2 * p + 1) } else { (p, p + half) };
        // The kinds of position take the pairs in turn, each as many as its section has: a text's
        // position for the first three, and none for the pairs beyond.
        let turned = rope.normal || {
            let sector = p % sections.iter().sum::<usize>();
            sector < 3 * sections[sector % 3]
        };
        let freq = f64::from(rope.freq_base).powf(-2.0 * p as f64 / rope.dim as f64);
        let angle = if turned { position as f64 * freq } else { 0.0 };
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (f64::from(head[i]), f64::from(head[j]));
        head[i] = (a * cos - b * sin) as f32;
        head[j] = (a * sin + b * cos) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::reference::pieces;

    /// The indexer's parts are those of Mistral 5 Nano's reference, which is held to llama.cpp:
    /// the layer norm, the weighted scores and the cells picked by them, among them many that
    /// score 0 and some below.
    #[test]
    fn a_weighted_indexer_norms_and_picks_as_mistrals_reference() {
        let mut rng = ares_testing::Rng(411);
        let (weight, bias) = (rng.floats(16, 2.0), rng.floats(16, 1.0));
        let x: Vec<f32> = rng.floats(48, 3.0).iter().map(|v| v + 5.0).collect();
        let w = NormTensors { weight: weight.clone(), bias: Some(bias.clone()) };
        let got = index_normed(&x, 16, &w, IndexNorm::Layer(1e-6));
        for (x, got) in x.as_chunks::<16>().0.iter().zip(got.as_chunks::<16>().0) {
            let mut want = [0.0; 16];
            pieces::layer_norm(x, [&weight, &bias], 1e-6, &mut want);
            assert_eq!(*got, want);
        }

        let (heads, width, cells, top_k) = (4, 16, 300, 128);
        let u = rng.floats(heads * width, 1.0);
        let mut w = rng.floats(heads, 1.0);
        (w[0], w[1]) = (w[0].abs(), -w[1].abs());
        let mut scores = Vec::new();
        for cell in 0..cells {
            // Every third cell scores 0, like one that no head likes.
            let mut key = rng.floats(width, 1.0);
            if cell % 3 == 0 {
                key.fill(0.0);
            }
            let wide: Vec<f64> = key.iter().map(|v| f64::from(*v)).collect();
            let got = block_score(&u, Some(&w), &wide);
            let want = pieces::cell_score(&u, &w, &key);
            assert!((got - want).abs() <= 1e-6 * want.abs(), "cell {cell}: {got} for {want}");
            scores.push(want);
        }
        assert!(scores.iter().any(|s| *s < 0.0) && scores.iter().any(|s| *s > 0.0));
        let mut got: Vec<u32> = by_score(&scores)[..top_k].iter().map(|c| *c as u32).collect();
        got.sort_unstable();
        assert_eq!(got, pieces::select_cells(top_k, &scores));
    }
}
