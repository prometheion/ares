//! The operations of the forward pass that are particular to `nemochonk`, one
//! function per formula of `docs/dev/studies/mistral-5-nano.md`, sections 2 and
//! 3. Each takes plain slices, so a GPU kernel can be given the same input and
//! compared with the output. Sums are in `f64` in the order the comments name;
//! every result is rounded to `f32` once.

use crate::reference::{delta_step, dot, rms_scale, sigmoid, silu, widen};

/// What a half of a layer reads of the residual: `out = sum_s read[s] * h[s]`,
/// the streams in order. `h` holds them one after the other, `out.len()` values
/// each. The norm behind it is [`crate::reference::rms_norm`].
pub fn stream_read(h: &[f32], read: &[f32], out: &mut [f32]) {
    let n = out.len();
    debug_assert_eq!(h.len(), read.len() * n);
    for (i, o) in out.iter_mut().enumerate() {
        let sum: f64 =
            read.iter().enumerate().map(|(s, &r)| f64::from(r) * f64::from(h[s * n + i])).sum();
        *o = sum as f32;
    }
}

/// What a half of a layer writes back: `h[s] = keep[s] * h[s] + write[s] * u`.
pub fn stream_write(h: &mut [f32], keep: &[f32], write: &[f32], u: &[f32]) {
    debug_assert_eq!(h.len(), keep.len() * u.len());
    for ((stream, &keep), &write) in h.chunks_exact_mut(u.len()).zip(keep).zip(write) {
        for (h, &u) in stream.iter_mut().zip(u) {
            *h = (f64::from(*h) * f64::from(keep) + f64::from(write) * f64::from(u)) as f32;
        }
    }
}

/// The activation of every feed-forward part, in place:
/// `max(0, clamp * tanh(x / clamp))^2`, at most `clamp^2`.
pub fn clamped_relu2(x: &mut [f32], clamp: f32) {
    let clamp = f64::from(clamp);
    for x in x {
        let bent = (clamp * (f64::from(*x) / clamp).tanh()).max(0.0);
        *x = (bent * bent) as f32;
    }
}

/// A layer norm: `(x - mean(x)) / sqrt(var(x) + eps) * weight + bias`, the
/// variance the mean of the squares. Unlike an RMS norm it takes the mean away.
pub fn layer_norm(x: &[f32], [weight, bias]: [&[f32]; 2], eps: f32, out: &mut [f32]) {
    debug_assert!(x.len() == weight.len() && x.len() == bias.len() && x.len() == out.len());
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (var + f64::from(eps)).sqrt();
    for (i, o) in out.iter_mut().enumerate() {
        let normed = (f64::from(x[i]) - mean) * scale;
        *o = (normed * f64::from(weight[i]) + f64::from(bias[i])) as f32;
    }
}

/// The score of one cell for one row: `sum_j w[j] * max(0, u[j] . key)` over
/// the indexer's query heads `j` in order (`u` holds them one after the other).
/// `w` has a sign, so a score has one too. A cell whose products are all
/// negative scores 0, never -0.
pub fn cell_score(u: &[f32], w: &[f32], key: &[f32]) -> f32 {
    debug_assert_eq!(u.len(), w.len() * key.len());
    let key = widen(key);
    u.chunks_exact(key.len())
        .zip(w)
        .fold(0.0, |sum, (head, &w)| sum + f64::from(w) * dot(&key, head).max(0.0)) as f32
}

/// The cells a row attends to, ascending: all it sees up to `top_k`, else the
/// `top_k` of the largest score. `scores` has a value for every cell the row
/// sees, its own included; no cell has a fixed place among the picks. Negative
/// scores are ordered like the others. Of equal scores the lower cell comes
/// first: the model leaves that order open, and several cells score exactly 0
/// where no query head likes them.
pub fn select_cells(top_k: usize, scores: &[f32]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    if scores.len() > top_k {
        // A stable sort keeps the lower cell first among equal scores.
        order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
        order.truncate(top_k);
        order.sort_unstable();
    }
    order
}

/// One query head over a list of cells:
///
/// ```text
/// w[c] = softmax over the cells of (q . key(c)) / sqrt(q.len())
/// out  = sum_c w[c] * value(c)
/// ```
///
/// Scores are [`dot`]s; the softmax subtracts the largest score, sums the
/// exponentials in list order and divides once at the end; the weighted sum
/// of the values runs in list order.
pub fn attend<'a>(
    q: &[f32],
    cells: &[u32],
    key: impl Fn(u32) -> &'a [f32],
    value: impl Fn(u32) -> &'a [f32],
    out: &mut [f32],
) {
    let q = widen(q);
    let scale = 1.0 / (q.len() as f64).sqrt();
    let scores: Vec<f64> = cells.iter().map(|&c| dot(&q, key(c)) * scale).collect();
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut sum = vec![0.0f64; out.len()];
    for (&cell, w) in cells.iter().zip(&weights) {
        for (sum, &v) in sum.iter_mut().zip(value(cell)) {
            *sum += w * f64::from(v);
        }
    }
    for (o, sum) in out.iter_mut().zip(&sum) {
        *o = (sum / total) as f32;
    }
}

/// One token for one head of the delta product, changing the matrix `s`
/// (`[value][key]`, stored as `f32`):
///
/// ```text
/// S   = exp(g) * S
/// S   = S + beta[i] * (v[i] - S k[i]) k[i]^T        for every update i in order
/// out = S q / sqrt(q.len())
/// ```
///
/// The decay acts once, in front of the first update, and the state is read
/// once, behind the last. `updates` holds `(k, v, beta)` of each. An update is
/// [`delta_step`], which rounds the matrix to `f32` behind it.
pub fn delta_product(
    s: &mut [f32],
    q: &[f32],
    updates: &[(&[f32], &[f32], f32)],
    g: f32,
    mut out: Option<&mut [f32]>,
) {
    for (i, &(k, v, beta)) in updates.iter().enumerate() {
        let decay = if i == 0 { g } else { 0.0 };
        let read = if i + 1 == updates.len() { out.as_deref_mut() } else { None };
        delta_step(s, q, k, v, decay, beta, read);
    }
}

/// The output of one head of the delta product: `out = rms(o * silu(z)) * norm`,
/// the RMS over the head's values. The gate comes in front of the norm.
pub fn gated_head_norm(o: &[f32], z: &[f32], norm: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert!(o.len() == z.len() && o.len() == norm.len() && o.len() == out.len());
    let gated: Vec<f32> =
        o.iter().zip(z).map(|(&o, &z)| (f64::from(o) * silu(f64::from(z))) as f32).collect();
    let scale = rms_scale(&gated, eps);
    for ((out, &x), &w) in out.iter_mut().zip(&gated).zip(norm) {
        *out = (f64::from(x) * scale * f64::from(w)) as f32;
    }
}

/// The router's choice for one row: the `ids.len()` experts with the largest
/// `sigmoid(logit) + bias`, largest first and equal ones by lower index first,
/// and their weights `scale * p[id] / sum(p of the chosen)` with
/// `p = sigmoid(logit)`: the bias chooses and does not weigh.
pub fn route(logits: &[f32], bias: &[f32], scale: f32, ids: &mut [u32], weights: &mut [f32]) {
    debug_assert!(logits.len() == bias.len() && ids.len() == weights.len());
    let p: Vec<f64> = logits.iter().map(|&x| sigmoid(f64::from(x))).collect();
    let score = |e: u32| p[e as usize] + f64::from(bias[e as usize]);
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
    ids.copy_from_slice(&order[..ids.len()]);
    let sum: f64 = ids.iter().map(|&e| p[e as usize]).sum();
    for (w, &e) in weights.iter_mut().zip(ids.iter()) {
        *w = (f64::from(scale) * p[e as usize] / sum) as f32;
    }
}

/// The weighted sum of the picked experts, `out = sum_j weights[j] *
/// outputs[j]`, in rank order (`outputs` holds them one after the other). A
/// norm follows it, so every pick must be in the sum.
pub fn experts_sum(outputs: &[f32], weights: &[f32], out: &mut [f32]) {
    let n = out.len();
    debug_assert_eq!(outputs.len(), weights.len() * n);
    for (i, o) in out.iter_mut().enumerate() {
        let sum: f64 = weights
            .iter()
            .enumerate()
            .map(|(j, &w)| f64::from(w) * f64::from(outputs[j * n + i]))
            .sum();
        *o = sum as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_is_read_scaled_and_kept_by_its_own_weights() {
        let mut h = [1.0f32, 2.0, 10.0, 20.0];
        let mut read = [0.0f32; 2];
        stream_read(&h, &[1.0, 0.5], &mut read);
        assert_eq!(read, [6.0, 12.0]);
        stream_write(&mut h, &[0.5, 1.0], &[2.0, -1.0], &[1.0, 3.0]);
        assert_eq!(h, [2.5, 7.0, 9.0, 17.0]);
    }

    #[test]
    fn the_activation_bends_at_its_clamp() {
        let mut x = [-3.0f32, 0.0, 0.5, 16.0, 1000.0];
        clamped_relu2(&mut x, 16.0);
        assert_eq!((x[0], x[1], x[4]), (0.0, 0.0, 256.0));
        assert!((x[2] - 0.25).abs() < 1e-3, "nearly the square where x is small: {}", x[2]);
        let bent = (16.0 * 1.0f64.tanh()).powi(2) as f32;
        assert_eq!(x[3], bent);
        assert!(bent < 150.0, "far from the 256 of a cut");
    }

    #[test]
    fn a_layer_norm_takes_the_mean_away() {
        let mut out = [0.0f32; 4];
        let ones = [1.0f32; 4];
        layer_norm(&[5.0, 7.0, 5.0, 7.0], [&ones, &[0.0; 4]], 0.0, &mut out);
        assert_eq!(out, [-1.0, 1.0, -1.0, 1.0]);
        layer_norm(&[5.0, 7.0, 5.0, 7.0], [&[2.0; 4], &ones], 0.0, &mut out);
        assert_eq!(out, [-1.0, 3.0, -1.0, 3.0]);
        // A constant row is nothing but the bias.
        layer_norm(&[4.0; 4], [&ones, &[0.5; 4]], 1e-6, &mut out);
        assert_eq!(out, [0.5; 4]);
    }

    /// Mistake 7 of the study's list: a negative weight cut to 0, or all
    /// negative scores ranked alike.
    #[test]
    fn negative_scores_are_ordered_like_the_others() {
        // One head, weight -1: the score is minus the product where that is positive.
        let u = [1.0f32, 0.0];
        let keys: Vec<[f32; 2]> =
            (0..40).map(|cell| [((cell * 7) % 40) as f32 + 1.0, 3.0]).collect();
        let scores: Vec<f32> = keys.iter().map(|key| cell_score(&u, &[-1.0], key)).collect();
        assert!(scores.iter().all(|&s| s < 0.0));
        let picks = select_cells(32, &scores);
        // The eight of the largest product are left out.
        let expected: Vec<u32> = (0..40).filter(|&cell| keys[cell as usize][0] <= 32.0).collect();
        assert_eq!(picks, expected);
        // Two heads: the rectifier acts on each product, in front of the weight.
        assert_eq!(cell_score(&[1.0, 0.0, -1.0, 0.0], &[-2.0, 5.0], &[3.0, 0.0]), -6.0);
        assert_eq!(cell_score(&[1.0, 0.0, -1.0, 0.0], &[-2.0, 5.0], &[-3.0, 0.0]), 15.0);
    }

    #[test]
    fn equal_scores_give_the_lower_cells_and_zero_has_one_sign() {
        // No product is positive: a negative weight must not make the zero a -0, which
        // `total_cmp` and a key made of a float's bits rank below 0.
        let zero = cell_score(&[-1.0], &[-1.0], &[1.0]);
        assert_eq!(zero.to_bits(), 0.0f32.to_bits());
        assert_eq!(select_cells(2, &[0.0, -1.0, 0.0, 0.0]), [0, 2]);
        assert_eq!(select_cells(4, &[0.0, -1.0, 0.0, 0.0]), [0, 1, 2, 3]);
        // The row's own cell, the last, has no fixed place.
        assert_eq!(select_cells(2, &[3.0, 2.0, 1.0]), [0, 1]);
    }

    /// Mistake 2 of the study's list: the decay on every update, or the read
    /// behind the first.
    #[test]
    fn the_decay_acts_once_and_the_read_comes_last() {
        // Two keys, one value; the updates write along the two axes.
        let mut s = [8.0f32, 8.0];
        let g = 0.5f32.ln();
        let (k1, k2) = ([1.0f32, 0.0], [0.0f32, 1.0]);
        let (v1, v2) = ([2.0f32], [6.0f32]);
        let updates: [(&[f32], &[f32], f32); 2] = [(&k1, &v1, 0.5), (&k2, &v2, 1.0)];
        let mut out = [0.0f32];
        delta_product(&mut s, &[1.0, 1.0], &updates, g, Some(&mut out));
        // Decayed to 4: the first goes halfway to 2, the second all the way to 6.
        assert!((s[0] - 3.0).abs() < 1e-6 && (s[1] - 6.0).abs() < 1e-6, "{s:?}");
        assert!((out[0] - 9.0 / 2.0f32.sqrt()).abs() < 1e-6, "{out:?}");
    }

    /// The largest factor of the real file: the exponent of a head's decay is in the
    /// thousands, and the state is forgotten, not a NaN.
    #[test]
    fn an_exponent_in_the_thousands_forgets_the_state() {
        let mut s = [5.0f32, -7.0];
        let mut out = [0.0f32];
        delta_product(&mut s, &[0.0, 1.0], &[(&[0.0, 1.0], &[3.0], 1.0)], -9039.0, Some(&mut out));
        assert_eq!(s, [0.0, 3.0]);
        assert!((out[0] - 3.0 / 2.0f32.sqrt()).abs() < 1e-6);
    }

    /// Mistake 4 of the study's list.
    #[test]
    fn the_gate_comes_in_front_of_the_norm() {
        let mut out = [0.0f32; 2];
        gated_head_norm(&[1.0, 1.0], &[40.0, -40.0], &[1.0, 1.0], 0.0, &mut out);
        // Only the first value passes the gate; the norm then sees that value and a zero.
        assert!((out[0] - 2.0f32.sqrt()).abs() < 1e-6 && out[1].abs() < 1e-6, "{out:?}");
    }

    /// Mistake 5 of the study's list.
    #[test]
    fn the_bias_of_the_router_chooses_and_does_not_weigh() {
        let logits = [2.0f32, 1.0, 0.0, -3.0];
        let (mut ids, mut weights) = ([0u32; 2], [0.0f32; 2]);
        route(&logits, &[0.0; 4], 3.16, &mut ids, &mut weights);
        assert_eq!(ids, [0, 1]);
        route(&logits, &[0.0, 0.0, 0.0, 1.0], 3.16, &mut ids, &mut weights);
        assert_eq!(ids, [3, 0], "0.047 + 1 is more than 0.881");
        let p = [sigmoid(-3.0), sigmoid(2.0)];
        for (w, p_own) in weights.iter().zip(p) {
            assert!((f64::from(*w) - 3.16 * p_own / (p[0] + p[1])).abs() < 1e-6, "{weights:?}");
        }
    }
}
