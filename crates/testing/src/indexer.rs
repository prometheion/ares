//! What the tests of both backends share about the indexer of the sparse attention: rows of
//! scores that make its selection hard, and the reference's picks.

use crate::Rng;

/// A positive value, of many sizes.
fn spread(rng: &mut Rng) -> f32 {
    (rng.unit().abs() + 1e-3) * 2.0f32.powi(rng.below(12) as i32)
}

/// Rows of `n` scores for a selection of `k` of them, each with the name of what it is made of.
/// Scores have a sign where the heads of an indexer have weights, and most can be negative.
pub fn signed_rows(rng: &mut Rng, n: usize, k: usize) -> Vec<(&'static str, Vec<f32>)> {
    let mut row = |f: fn(&mut Rng) -> f32| -> Vec<f32> { (0..n).map(|_| f(rng)).collect() };
    let mut rows = vec![
        ("all negative", row(|r| -spread(r))),
        ("nine in ten negative", row(|r| if r.below(10) == 0 { spread(r) } else { -spread(r) })),
        ("all positive", row(spread)),
        ("few levels of both signs", row(|r| (r.below(9) as f32 - 6.0) * 0.25)),
    ];
    // The K-th score is a zero: k / 2 scores above it, then zeros of both signs, which are one
    // value, and the rest below.
    let mut zeros = row(|r| match r.below(2) {
        0 => -spread(r),
        _ => [0.0, -0.0][r.below(2) as usize],
    });
    for _ in 0..k / 2 {
        let at = rng.below(n as u64) as usize;
        zeros[at] = spread(rng);
    }
    rows.push(("zeros of both signs at the edge", zeros));
    rows
}

/// Weights of `rows` rows for `heads` heads each: all negative, nine in ten negative, all positive
/// and of both signs in turn. `u . P` of random values is below 0 for half of the heads, so a row
/// with negative weights has some cells that no head likes, which score 0, above all others.
pub fn head_weights(rng: &mut Rng, rows: usize, heads: usize) -> Vec<f32> {
    let mut weights = Vec::with_capacity(rows * heads);
    for row in 0..rows {
        for _ in 0..heads {
            let size = 0.05 + rng.unit().abs();
            let negative = match row % 4 {
                0 => true,
                1 => rng.below(10) != 0,
                2 => false,
                _ => rng.below(2) == 0,
            };
            weights.push(if negative { -size } else { size });
        }
    }
    weights
}

/// The score of a key for one row in f64, by its definition: the sum over the heads of
/// `w * max(0, u . key)`, with every weight 1 where there are none. `u` holds the heads one behind
/// the other, each as wide as the key.
pub fn cell_score(u: &[f32], weights: Option<&[f32]>, key: &[f32]) -> f64 {
    let heads = u.chunks_exact(key.len()).enumerate();
    heads
        .map(|(e, head)| {
            let dot: f64 = head.iter().zip(key).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
            weights.map_or(1.0, |w| f64::from(w[e])) * dot.max(0.0)
        })
        .sum()
}

/// The `k` places of the largest scores, ascending; of equal scores (`0.0` and `-0.0` are) the
/// lower place. All of them when there are no more than `k`.
pub fn best(scores: &[f32], k: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    if scores.len() > k {
        // A stable sort keeps the lower place first among equal scores.
        order.sort_by(|&a, &b| scores[b as usize].partial_cmp(&scores[a as usize]).unwrap());
        order.truncate(k);
        order.sort_unstable();
    }
    order
}
