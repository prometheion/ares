//! The small helpers of the tests: the files the environment names, values
//! read from bytes, how far one row of values is from another, the token a row
//! of logits picks and how close another token comes to it, and a random
//! generator.

use std::path::{Path, PathBuf};

/// The path in the variable `name`; `None` when it is not set, and a line that
/// says the test is skipped.
pub fn env_path(name: &str) -> Option<PathBuf> {
    match std::env::var_os(name) {
        Some(path) => Some(path.into()),
        None => {
            eprintln!("skipped: set {name} to run this test");
            None
        }
    }
}

/// The `f32` values of a file, as a capture writes them.
pub fn read_f32(path: &Path) -> Vec<f32> {
    floats(&std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// `bytes` as little-endian `f32` values.
pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// `|got - want| / |want|` over all values (L2).
pub fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        d += (f64::from(*g) - f64::from(*w)).powi(2);
        n += f64::from(*w).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}

/// Largest absolute difference relative to the largest value of the reference.
pub fn rel_max(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f64, |m, v| m.max(f64::from(*v).abs())).max(1e-30);
    got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((f64::from(*g) - f64::from(*w)).abs()))
        / scale
}

/// The largest value's index (the first of equal ones).
pub fn argmax(x: &[f32]) -> u32 {
    argmax_lead(x).0
}

/// The largest value's index (the first of equal ones) and its lead over the
/// second largest.
pub fn argmax_lead(x: &[f32]) -> (u32, f32) {
    let mut best = 0;
    let mut second = f32::NEG_INFINITY;
    for i in 1..x.len() {
        if x[i] > x[best] {
            second = x[best];
            best = i;
        } else if x[i] > second {
            second = x[i];
        }
    }
    (best as u32, x[best] - second)
}

/// How far `token` falls behind the most likely token of a row of `logits`, as
/// a share of the RMS of the row's logits: 0 for the most likely token.
pub fn behind_the_best(logits: &[f32], token: u32) -> f64 {
    let best = logits.iter().copied().fold(f32::MIN, f32::max);
    let rms =
        (logits.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / logits.len() as f64).sqrt();
    f64::from(best - logits[token as usize]) / rms.max(1e-30)
}

/// Whether `token` is the most likely token of `want`, a reference's logits, up
/// to what an `error` of the logits that picked it (their relative RMS from
/// `want`) can move: within three times that of the largest logit, and within a
/// hundredth of the logits' RMS (the error is a mean over the row; the logits
/// of a made-up model's top tokens lie close together). A token that passes and
/// is not the most likely one is a near tie; the greedy texts of a made-up
/// model part at such tokens, which the device's arithmetic picks one way and
/// the reference's the other.
pub fn is_near_best(token: u32, want: &[f32], error: f64) -> bool {
    behind_the_best(want, token) <= 3.0 * error + 1e-2
}

/// The pairs of blocks at which a selection of a row past the dense limit was a near tie: two
/// blocks next to each other in the order of their scores, where the cells the row reads change
/// between them (the last block taken and the first left, and the last two taken when the last
/// gives only part of its cells), whose scores lie within `bound` of each other (relative to the
/// larger). `cells` are the cells the row read and `scores` its blocks' scores (the reference's
/// `Observer::selection`); `block` is the indexer's cells per block. A device whose scores of
/// such a pair come out the other way round reads other cells than the reference.
pub fn selection_near_ties(
    block: usize,
    cells: &[u32],
    scores: &[f32],
    bound: f32,
) -> Vec<(usize, usize)> {
    let taken = |j: usize| cells.iter().filter(|c| **c as usize / block == j).count();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let picked = order.iter().take_while(|j| taken(**j) > 0).count();
    let close = |a: usize, b: usize| {
        let (a, b) = (scores[order[a]], scores[order[b]]);
        (a - b).abs() <= bound * a.abs().max(b.abs()).max(1.0)
    };
    let partial = picked > 0 && taken(order[picked - 1]) < block;
    let mut pairs = Vec::new();
    if picked > 0 && picked < scores.len() && close(picked - 1, picked) {
        pairs.push((order[picked - 1], order[picked]));
    }
    if partial && picked >= 2 && close(picked - 2, picked - 1) {
        pairs.push((order[picked - 2], order[picked - 1]));
    }
    pairs
}

/// A xorshift generator: the same seed gives the same values.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// `n` values in `[-scale, scale)`.
    pub fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }

    /// A number below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 20) % n
    }
}

/// Checks that two runs of a request gave the same tokens and the same
/// log-probabilities, up to `limit` nats (rounding differs with the sizes of
/// the steps that compute a row). A missing or wrong state moves a token or
/// its probability far beyond that.
#[track_caller]
pub fn assert_logprobs_close(what: &str, got: &[(u32, f32)], want: &[(u32, f32)], limit: f32) {
    assert_eq!(want.len(), got.len(), "{what}: {} tokens against {}", got.len(), want.len());
    assert!(!want.is_empty(), "{what}: no token probability was reported");
    for (i, (&(got_token, got_lp), &(want_token, want_lp))) in got.iter().zip(want).enumerate() {
        let diff = (got_lp - want_lp).abs();
        if got_token != want_token {
            // Two runs may pick different tokens at a near tie; their
            // log-probabilities are then the same within the limit. After
            // that the contexts differ and the rest is expected to differ.
            assert!(
                diff <= limit,
                "{what}: token {i}: {got_token} (logprob {got_lp}) against {want_token} \
                 ({want_lp}), {diff} nats apart, not a near tie"
            );
            return;
        }
        assert!(
            diff <= limit,
            "{what}: token {i} ({want_token}): logprob {got_lp} against {want_lp}, {diff} nats \
             apart"
        );
    }
}

/// The log-probabilities of a row of logits, as the self-check judges them.
pub fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (f64::from(l) - max).exp()).sum();
    let base = sum.ln() + max;
    logits.iter().map(|&l| f64::from(l) - base).collect()
}
