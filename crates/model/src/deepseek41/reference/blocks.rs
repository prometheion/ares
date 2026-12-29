//! The parts of `deepseek41` that do not need attention, one function a
//! formula of `docs/dev/studies/deepseek-v41-flash.md`, sections 2 and 3.
//! Storage and results are `f32`; sums and transcendental functions are `f64`
//! with one rounding per result. No rounding of another engine is imitated.

use crate::deepseek41::config::{Config, Engram};
use crate::deepseek41::reference::ops::{Rounding, round8};
use crate::deepseek41::weights::{EngramWeights, Matrix, MoeWeights, StreamMixer};
use crate::reference::{matmul, rms_norm, rms_scale, sigmoid, silu, softplus};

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
/// Follows llama.cpp's `llama_model_deepseek41::engram_hash`
/// (`src/models/deepseek41.cpp:242-279` at commit
/// `2ce91a907516f72be176f3bd9eb39a578b033060`).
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
    engram_project_with(w, gathered, Rounding::Plain)
}

pub(crate) fn engram_project_with(
    w: &EngramWeights<'_>,
    gathered: &[f32],
    rounding: Rounding,
) -> Vec<f32> {
    let mut input = gathered.to_vec();
    if rounding == Rounding::AsTrained {
        round8(&mut input);
    }
    matmul(1, &w.kv, &input, 1)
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

/// The coefficients of one hyper-connection mixer.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixes {
    /// The collapse weights of the streams (`pre`).
    pub pre: Vec<f32>,
    /// The weight of the sublayer output in each new stream (`post`).
    pub post: Vec<f32>,
    /// The mixing matrix `C[j][k]` of `hc` rows of `hc` columns: source `j`,
    /// destination `k`.
    pub comb: Vec<f32>,
}

fn hc_norm_rows(comb: &mut [f64], hc: usize, eps: f64) {
    for j in 0..hc {
        let row = &mut comb[j * hc..(j + 1) * hc];
        let sum: f64 = row.iter().sum::<f64>() + eps;
        for v in row {
            *v /= sum;
        }
    }
}

fn hc_norm_cols(comb: &mut [f64], hc: usize, eps: f64) {
    for k in 0..hc {
        let sum: f64 = (0..hc).map(|j| comb[j * hc + k]).sum::<f64>() + eps;
        for j in 0..hc {
            comb[j * hc + k] /= sum;
        }
    }
}

/// The mix of one half of a layer:
///
/// ```text
/// z       = fn @ (h as one vector) / sqrt(mean(h^2) + eps)
/// pre[s]  = sigmoid(z[s] * scale[0] + base[s]) + eps
/// post[s] = 2 * sigmoid(z[hc + s] * scale[1] + base[hc + s])
/// C[j][k] = z[2 hc + j hc + k] * scale[2] + base[2 hc + j hc + k]
/// C       = softmax of each row j over k, plus eps
/// C       = C / (column sums + eps)
/// (iterations - 1) times: rows, then columns
/// ```
///
/// The mean is over all `hc * n_embd` values of `h`.
pub fn hc_mix(config: &Config, mixer: &StreamMixer<'_>, h: &[f32]) -> Mixes {
    hc_mix_values(
        config.n_embd,
        config.hyper_connection.count,
        config.rms_eps,
        config.hyper_connection.epsilon,
        config.hyper_connection.sinkhorn_iterations,
        mixer,
        h,
    )
}

pub(crate) fn hc_mix_values(
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
    epsilon: f32,
    sinkhorn_iterations: usize,
    mixer: &StreamMixer<'_>,
    h: &[f32],
) -> Mixes {
    let n = n_embd;
    let wide = hc * n;
    assert_eq!(h.len(), wide, "one vector of hc * n_embd values");
    let n_mix = hc * (2 + hc);
    let mut z = matmul(1, &mixer.function, h, 1);
    assert_eq!(z.len(), n_mix, "one mix value per pre, post and matrix entry");
    let rsqrt = rms_scale(h, rms_eps);
    for v in &mut z {
        *v = (f64::from(*v) * rsqrt) as f32;
    }
    let eps = f64::from(epsilon);
    let scale = &mixer.scale;
    let base = &mixer.base;
    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    for s in 0..hc {
        let raw = f64::from(z[s]) * f64::from(scale[0]) + f64::from(base[s]);
        pre[s] = (sigmoid(raw) + eps) as f32;
        let raw = f64::from(z[hc + s]) * f64::from(scale[1]) + f64::from(base[hc + s]);
        post[s] = (2.0 * sigmoid(raw)) as f32;
    }
    let mut comb = vec![0.0f64; hc * hc];
    for j in 0..hc {
        let row = &mut comb[j * hc..(j + 1) * hc];
        let mut max = f64::NEG_INFINITY;
        for (k, v) in row.iter_mut().enumerate() {
            let at = 2 * hc + j * hc + k;
            let raw = f64::from(z[at]) * f64::from(scale[2]) + f64::from(base[at]);
            *v = raw;
            max = max.max(raw);
        }
        let mut sum = 0.0f64;
        for v in row.iter_mut() {
            let e = (*v - max).exp();
            *v = e;
            sum += e;
        }
        for v in row.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    hc_norm_cols(&mut comb, hc, eps);
    for _ in 1..sinkhorn_iterations {
        hc_norm_rows(&mut comb, hc, eps);
        hc_norm_cols(&mut comb, hc, eps);
    }
    Mixes { pre, post, comb: comb.into_iter().map(|v| v as f32).collect() }
}

/// Collapses the streams to one: `out = sum_s weight[s] * h[s]`.
pub fn hc_read(config: &Config, h: &[f32], weight: &[f32]) -> Vec<f32> {
    hc_read_values(config.n_embd, config.hyper_connection.count, h, weight)
}

pub(crate) fn hc_read_values(n_embd: usize, hc: usize, h: &[f32], weight: &[f32]) -> Vec<f32> {
    let n = n_embd;
    assert_eq!(h.len(), hc * n, "one row of n_embd per stream");
    assert_eq!(weight.len(), hc, "one weight per stream");
    let mut out = vec![0.0f32; n];
    for (d, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (s, &w) in weight.iter().enumerate() {
            sum += f64::from(w) * f64::from(h[s * n + d]);
        }
        *o = sum as f32;
    }
    out
}

/// Writes a sublayer output back to the streams, reading the mixing matrix by
/// columns:
///
/// ```text
/// out[t] = post[t] * y + sum_s C[s][t] * h[s]
/// ```
pub fn hc_write(config: &Config, h: &[f32], y: &[f32], post: &[f32], comb: &[f32]) -> Vec<f32> {
    hc_write_values(config.n_embd, config.hyper_connection.count, h, y, post, comb)
}

pub(crate) fn hc_write_values(
    n_embd: usize,
    hc: usize,
    h: &[f32],
    y: &[f32],
    post: &[f32],
    comb: &[f32],
) -> Vec<f32> {
    let n = n_embd;
    assert_eq!(h.len(), hc * n, "one row of n_embd per stream");
    assert_eq!(y.len(), n, "one sublayer output of n_embd values");
    assert_eq!(post.len(), hc, "one post weight per stream");
    assert_eq!(comb.len(), hc * hc, "one hc x hc mixing matrix");
    let mut out = vec![0.0f32; hc * n];
    for (t, (&p, stream)) in post.iter().zip(out.chunks_exact_mut(n)).enumerate() {
        for (d, (o, &yy)) in stream.iter_mut().zip(y).enumerate() {
            let mut sum = f64::from(p) * f64::from(yy);
            for s in 0..hc {
                sum += f64::from(comb[s * hc + t]) * f64::from(h[s * n + d]);
            }
            *o = sum as f32;
        }
    }
    out
}

/// The router's scores and choice for one row.
#[derive(Clone, Debug, PartialEq)]
pub struct Routed {
    /// `sqrt(softplus(logit))` of every expert, in expert order.
    pub scores: Vec<f32>,
    /// The picked experts, strongest first and equal biased scores by lower id.
    pub ids: Vec<u32>,
    /// The weight of every pick, from the score without the bias.
    pub weights: Vec<f32>,
    /// Whether the choice had a tie at its border: an unpicked expert has
    /// the biased score of the last pick, summed in `f32` as the maker and
    /// kernels do.
    pub tie: bool,
}

/// The values of a feed-forward mix after each stage.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeStages {
    /// The router's scores, picks and weights.
    pub routing: Routed,
    /// The weighted sum of the routed experts.
    pub routed: Vec<f32>,
    /// The shared expert's output.
    pub shared: Vec<f32>,
    /// The routed sum plus the shared expert.
    pub output: Vec<f32>,
}

/// The router's score of every expert: `sqrt(softplus(router @ x))`, in
/// expert order.
pub fn router_scores(moe: &MoeWeights<'_>, x: &[f32]) -> Vec<f32> {
    let logits = matmul(1, &moe.router, x, 1);
    logits.into_iter().map(|logit| softplus(f64::from(logit)).sqrt() as f32).collect()
}

/// Picks the `config.experts.used` experts with the largest `score + bias`,
/// largest first and equal ones by lower id first, and weighs them with
/// `scale * score / (sum of picked scores + 1e-20)` (the division is left out
/// for a single pick, as in the model's `Gate.forward`). The bias picks and
/// does not weigh. The biased scores are summed in `f32`; the last flag is
/// whether the choice had a tie at its border.
pub fn router_pick(config: &Config, scores: &[f32], bias: &[f32]) -> (Vec<u32>, Vec<f32>, bool) {
    let e = &config.experts;
    assert_eq!(scores.len(), e.count, "one score per expert");
    assert_eq!(bias.len(), e.count, "one bias per expert");
    assert!(e.used > 0 && e.used <= e.count, "the number of picks must fit the experts");
    let biased = |id: u32| scores[id as usize] + bias[id as usize];
    let mut order: Vec<u32> = (0..e.count as u32).collect();
    order.sort_by(|&a, &b| biased(b).total_cmp(&biased(a)).then(a.cmp(&b)));
    let ids = order[..e.used].to_vec();
    let tie = if e.used == e.count {
        false
    } else {
        let border = biased(order[e.used - 1]);
        order[e.used..].iter().any(|&id| biased(id) == border)
    };
    let scale = f64::from(e.weights_scale);
    let weights = if e.used > 1 {
        let sum: f64 = ids.iter().map(|&id| f64::from(scores[id as usize])).sum();
        ids.iter()
            .map(|&id| (scale * f64::from(scores[id as usize]) / (sum + 1e-20)) as f32)
            .collect()
    } else {
        ids.iter().map(|&id| (scale * f64::from(scores[id as usize])) as f32).collect()
    };
    (ids, weights, tie)
}

/// The router of one row. The vision bias is used inside an image.
pub fn router(config: &Config, moe: &MoeWeights<'_>, x: &[f32], image: bool) -> Routed {
    let scores = router_scores(moe, x);
    let bias = if image { &moe.router_bias_vl } else { &moe.router_bias };
    let (ids, weights, tie) = router_pick(config, &scores, bias);
    Routed { scores, ids, weights, tie }
}

/// The SwiGLU activation with the clamps of a layer: the gate is clamped from
/// above, the up branch on both sides, then `silu(gate) * up`.
pub fn swiglu_clamped(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    assert_eq!(gate.len(), up.len(), "one gate and up value each");
    assert!(limit > 0.0 && limit.is_finite(), "the clamp must be positive and finite");
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = if g > limit { limit } else { g };
            let u = u.clamp(-limit, limit);
            (silu(f64::from(g)) * f64::from(u)) as f32
        })
        .collect()
}

/// `weight` scales the hidden values, in front of their rounding, as the maker's `Expert` does.
fn ffn(
    gate: &Matrix<'_>,
    up: &Matrix<'_>,
    down: &Matrix<'_>,
    x: &[f32],
    limit: f32,
    weight: f32,
    rounding: Rounding,
) -> Vec<f32> {
    let mut input = x.to_vec();
    if rounding == Rounding::AsTrained {
        round8(&mut input);
    }
    let g = matmul(1, gate, &input, 1);
    let u = matmul(1, up, &input, 1);
    let mut act = swiglu_clamped(&g, &u, limit);
    act.iter_mut().for_each(|v| *v *= weight);
    if rounding == Rounding::AsTrained {
        round8(&mut act);
    }
    matmul(1, down, &act, 1)
}

/// One routed expert of `layer`: `down @ (silu(min(gate @ x, clamp)) *
/// clamp(up @ x, -clamp, clamp))`.
pub fn expert_ffn(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    expert: usize,
    x: &[f32],
) -> Vec<f32> {
    expert_ffn_with(config, layer, moe, expert, x, 1.0, Rounding::Plain)
}

fn expert_ffn_with(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    expert: usize,
    x: &[f32],
    weight: f32,
    rounding: Rounding,
) -> Vec<f32> {
    assert!(expert < moe.gate_exps.n_expert(), "expert {expert} is outside the layer");
    ffn(
        &moe.gate_exps.expert(expert),
        &moe.up_exps.expert(expert),
        &moe.down_exps.expert(expert),
        x,
        config.layers[layer].clamp_exp,
        weight,
        rounding,
    )
}

/// The shared expert of `layer`, with no gate and its own clamp: `down @
/// (silu(min(gate @ x, clamp_shexp)) * clamp(up @ x, -clamp_shexp,
/// clamp_shexp))`.
pub fn shared_expert(config: &Config, layer: usize, moe: &MoeWeights<'_>, x: &[f32]) -> Vec<f32> {
    shared_expert_with(config, layer, moe, x, Rounding::Plain)
}

fn shared_expert_with(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
    rounding: Rounding,
) -> Vec<f32> {
    ffn(
        &moe.shared_gate,
        &moe.shared_up,
        &moe.shared_down,
        x,
        config.layers[layer].clamp_shexp,
        1.0,
        rounding,
    )
}

/// The weighted sum of the routed experts, in pick order: `sum_i weight[i] *
/// expert(ids[i], x)`.
pub fn routed_experts(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
    ids: &[u32],
    weights: &[f32],
) -> Vec<f32> {
    routed_experts_with(config, layer, moe, x, ids, weights, Rounding::Plain)
}

fn routed_experts_with(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
    ids: &[u32],
    weights: &[f32],
    rounding: Rounding,
) -> Vec<f32> {
    assert_eq!(ids.len(), weights.len(), "one weight per picked expert");
    let n = config.n_embd;
    let mut sum = vec![0.0f64; n];
    for (&id, &weight) in ids.iter().zip(weights) {
        // The maker weighs the hidden values, in front of their rounding. Without roundings the
        // weight stays on the output, where llama.cpp has it.
        let (inside, outside) =
            if rounding == Rounding::AsTrained { (weight, 1.0) } else { (1.0, weight) };
        let out = expert_ffn_with(config, layer, moe, id as usize, x, inside, rounding);
        for (s, &v) in sum.iter_mut().zip(&out) {
            *s += f64::from(outside) * f64::from(v);
        }
    }
    sum.into_iter().map(|v| v as f32).collect()
}

/// The mixture of experts of one row: the router's picks, their weighted sum
/// and the shared expert, returning the values after every stage.
pub fn moe(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
    image: bool,
) -> MoeStages {
    moe_with(config, layer, moe, x, image, Rounding::Plain)
}

pub(crate) fn moe_with(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
    image: bool,
    rounding: Rounding,
) -> MoeStages {
    let routing = router(config, moe, x, image);
    let routed =
        routed_experts_with(config, layer, moe, x, &routing.ids, &routing.weights, rounding);
    let shared = shared_expert_with(config, layer, moe, x, rounding);
    let output =
        routed.iter().zip(&shared).map(|(&r, &s)| (f64::from(r) + f64::from(s)) as f32).collect();
    MoeStages { routing, routed, shared, output }
}

/// The RMS norm with the description's epsilon: `x / sqrt(mean(x^2) + eps) *
/// weight`.
pub fn norm(config: &Config, x: &[f32], weight: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "one weight per input value");
    let mut out = vec![0.0f32; x.len()];
    rms_norm(x, weight, config.rms_eps, &mut out);
    out
}

/// The final mix of the streams: `sum_s pre[s] * h[s]`.
pub fn final_mix(config: &Config, h: &[f32], pre: &[f32]) -> Vec<f32> {
    hc_read(config, h, pre)
}

/// The logits of one row: `output @ (rms(final_mix(h, pre)) * output_norm)`.
pub fn output_head(
    config: &Config,
    output: &Matrix<'_>,
    output_norm: &[f32],
    h: &[f32],
    pre: &[f32],
) -> Vec<f32> {
    let mixed = final_mix(config, h, pre);
    let normed = norm(config, &mixed, output_norm);
    matmul(1, output, &normed, 1)
}
