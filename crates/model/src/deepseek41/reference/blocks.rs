//! The parts of `deepseek41` that do not need attention, one function a
//! formula of `docs/dev/studies/deepseek-v41-flash.md`, sections 2 and 3.
//! Storage and results are `f32`; sums and transcendental functions are `f64`
//! with one rounding per result. No rounding of another engine is imitated.

use crate::deepseek41::config::{Config, Engram};
use crate::deepseek41::weights::{EngramWeights, Matrix};
use crate::reference::{matmul, rms_scale, sigmoid};

/// One token as the Engram hash sees it: its id and whether it is an image
/// token, which cuts the n-gram and gets no Engram contribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramToken {
    /// The token id in the model's vocabulary.
    pub id: u32,
    /// Whether the token is inside an image span.
    pub image: bool,
}

/// The values of one Engram block after each stage.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramStages {
    /// The absolute table rows of the `(ngram_size - 1) * heads_per_ngram`
    /// hash columns, in column order.
    pub rows: Vec<u64>,
    /// The table rows side by side, `cols * row_dim` values.
    pub gathered: Vec<f32>,
    /// The projection to keys and value, `(n_stream + 1) * n_embd` values.
    pub projection: Vec<f32>,
    /// The gate of each stream.
    pub gates: Vec<f32>,
    /// The streams after the block, `n_stream * n_embd` values.
    pub output: Vec<f32>,
}

/// The compressed token id of `token`, or `None` when the token cuts the
/// n-gram: an image token, or an id outside the token map.
pub fn engram_token(e: &Engram, token: u32, image: bool) -> Option<u32> {
    if image {
        return None;
    }
    e.token_map.get(token as usize).copied()
}

/// The Engram table rows of one position of `layer`:
/// `(ngram_size - 1) * heads_per_ngram` absolute rows in the one table.
///
/// `tokens` holds the tokens ending at `position`, oldest first, at most the
/// last `ngram_size` of them. Missing older tokens, image tokens and ids
/// outside the token map cut the n-gram: they and all older tokens hash as the
/// pad token. The arithmetic is 64-bit wrapping and is exact.
pub fn engram_hash(e: &Engram, layer: usize, position: usize, tokens: &[EngramToken]) -> Vec<u64> {
    let layer_index = e.layer_index(layer).expect("the layer applies Engram");
    let ngram = e.ngram_size;
    let heads = e.heads_per_ngram;
    let cols = e.cols();
    let mult = &e.multipliers[layer_index * ngram..(layer_index + 1) * ngram];
    let pad = u64::from(e.pad_token);
    let current = tokens.last().expect("a token window has the current token");

    let mut toks = vec![pad; ngram];
    let mut blocked = false;
    for (s, slot) in toks.iter_mut().enumerate() {
        if blocked {
            *slot = pad;
            continue;
        }
        let source = if s == 0 {
            Some(*current)
        } else if position < s || s >= tokens.len() {
            None
        } else {
            Some(tokens[tokens.len() - 1 - s])
        };
        match source.and_then(|token| engram_token(e, token.id, token.image)) {
            Some(id) => *slot = u64::from(id),
            None => {
                blocked = true;
                *slot = pad;
            }
        }
    }

    let mut out = Vec::with_capacity(cols);
    let mut rolling = toks[0].wrapping_mul(mult[0]);
    for order in 1..ngram {
        rolling ^= toks[order].wrapping_mul(mult[order]);
        let first = layer_index * cols + (order - 1) * heads;
        for h in 0..heads {
            let col = first + h;
            out.push(e.head_offsets[col] + rolling % e.head_vocab_sizes[col]);
        }
    }
    out
}

/// Decodes the hash rows `rows` of `table`, side by side: `cols * row_dim`
/// values.
pub fn engram_gather(e: &Engram, table: &Matrix<'_>, rows: &[u64]) -> Vec<f32> {
    assert_eq!(rows.len(), e.cols(), "one table row for every hash column");
    let mut out = vec![0.0f32; rows.len() * e.row_dim];
    let mut row = vec![0.0f32; e.row_dim];
    for (j, &at) in rows.iter().enumerate() {
        let at = usize::try_from(at).expect("a table row fits in usize");
        assert!(at < table.rows(), "row {at} is outside the Engram table of {}", table.rows());
        table.decode_row(at, &mut row);
        out[j * e.row_dim..(j + 1) * e.row_dim].copy_from_slice(&row);
    }
    out
}

/// The projection of the gathered rows to the key of every stream and the
/// shared value: `engram_kv @ gathered`, `(n_stream + 1) * n_embd` values.
pub fn engram_project(w: &EngramWeights<'_>, gathered: &[f32]) -> Vec<f32> {
    matmul(1, &w.kv, gathered, 1)
}

/// The gate of every stream of one Engram row:
///
/// ```text
/// d[s] = sum(rms(h[s]) * rms(key[s]) * engram_gate[s]) / sqrt(n_embd)
/// gate[s] = sigmoid(sign(d[s]) * sqrt(max(|d[s]|, 1e-6)))
/// ```
///
/// `sign(0)` is +1. An image token gets a zero gate.
pub fn engram_gates(
    config: &Config,
    w: &EngramWeights<'_>,
    h: &[f32],
    projection: &[f32],
    image: bool,
) -> Vec<f32> {
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    assert_eq!(h.len(), hc * n, "one input stream row per stream");
    assert_eq!(projection.len(), (hc + 1) * n, "one key a stream and one value");
    assert_eq!(w.gate.len(), hc * n, "one gate weight per stream value");
    let mut gates = vec![0.0f32; hc];
    if image {
        return gates;
    }
    let scale = 1.0 / (n as f64).sqrt();
    for (s, gate) in gates.iter_mut().enumerate() {
        let hh = &h[s * n..(s + 1) * n];
        let kk = &projection[s * n..(s + 1) * n];
        let ww = &w.gate[s * n..(s + 1) * n];
        let mut dot = 0.0f64;
        for ((&hv, &wv), &kv) in hh.iter().zip(ww).zip(kk) {
            dot += f64::from(hv) * f64::from(wv) * f64::from(kv);
        }
        dot *= rms_scale(hh, config.rms_eps) * rms_scale(kk, config.rms_eps) * scale;
        let magnitude = dot.abs().max(1e-6).sqrt();
        let signed = if dot == 0.0 { magnitude } else { magnitude.copysign(dot) };
        *gate = sigmoid(signed) as f32;
    }
    gates
}

/// Adds each stream's gated value to it: `h[s] += gate[s] * value`, rounded
/// once per output.
pub fn engram_apply(h: &[f32], projection: &[f32], gates: &[f32]) -> Vec<f32> {
    let hc = gates.len();
    assert!(hc > 0 && h.len().is_multiple_of(hc), "h must be one row of n_embd per stream");
    let n = h.len() / hc;
    assert_eq!(projection.len(), (hc + 1) * n, "one key a stream and one value");
    let value = &projection[hc * n..(hc + 1) * n];
    let mut out = vec![0.0f32; h.len()];
    for (s, &gate) in gates.iter().enumerate() {
        let g = f64::from(gate);
        for ((o, &x), &v) in
            out[s * n..(s + 1) * n].iter_mut().zip(&h[s * n..(s + 1) * n]).zip(value)
        {
            *o = (f64::from(x) + g * f64::from(v)) as f32;
        }
    }
    out
}

/// Runs the Engram block of `layer` on the streams `h` with the given hash
/// `rows`, returning the values after every stage.
pub fn engram_block(
    config: &Config,
    e: &Engram,
    w: &EngramWeights<'_>,
    table: &Matrix<'_>,
    h: &[f32],
    rows: &[u64],
    image: bool,
) -> EngramStages {
    let gathered = engram_gather(e, table, rows);
    let projection = engram_project(w, &gathered);
    let gates = engram_gates(config, w, h, &projection, image);
    let output = engram_apply(h, &projection, &gates);
    EngramStages { rows: rows.to_vec(), gathered, projection, gates, output }
}
