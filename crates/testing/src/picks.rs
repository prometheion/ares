//! The comparison of two runs of one request by what they picked: the tokens
//! and their log-probabilities, with the most probable alternatives at each
//! place.
//!
//! Two runs that compute in different step sizes round differently, so their
//! log-probabilities differ a little and, at a near tie, one may pick the
//! other token. A run that computes from a wrong state (a cache that restored
//! the wrong pages, a batch that mixed two sequences) gives another
//! distribution. [`assert_close`] tells these apart by the lists of most
//! probable tokens, and only a model whose output depends on the context (the
//! served model with its unbiased head) can show the difference at all.

/// A token a run picked, its log-probability, and the most probable tokens at
/// that place (most probable first, with their log-probabilities).
#[derive(Clone, Debug, PartialEq)]
pub struct TokenPick {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

impl TokenPick {
    /// The log-probability of `token` at this place, when it is the pick or
    /// among the listed most probable tokens.
    pub fn lp_of(&self, token: u32) -> Option<f32> {
        if token == self.token {
            return Some(self.logprob);
        }
        self.top.iter().find(|&&(t, _)| t == token).map(|&(_, lp)| lp)
    }
}

/// Checks that two runs of a request gave the same tokens and the same
/// log-probabilities, up to `limit` nats (rounding differs with the sizes of
/// the steps that compute a row). A missing or wrong state moves a token or
/// its probability far beyond that.
///
/// Two runs may pick different tokens where the model has a near tie. That is
/// accepted only where both runs' distributions give *both* tokens the same
/// log-probability within `limit` (read from the lists of most probable
/// tokens): the two runs then have the same distribution up to rounding, and
/// the pick is one of its near-equal tokens. A different pick under a
/// different distribution (a wrong state) fails. The tokens after the first
/// that differs have different contexts and are not compared, and the runs may then end at
/// different lengths. Runs without such a tie must be of one length.
///
/// # Panics
///
/// Panics, with `what`, when the runs are not close.
#[track_caller]
pub fn assert_close(what: &str, got: &[TokenPick], want: &[TokenPick], limit: f32) {
    if let Err(why) = close(got, want, limit) {
        panic!("{what}: {why}");
    }
}

/// [`assert_close`] as a result, so that a test can show that it fails.
pub fn close(got: &[TokenPick], want: &[TokenPick], limit: f32) -> Result<(), String> {
    if want.is_empty() || got.is_empty() {
        return Err("no token probability was reported".into());
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g.token == w.token {
            let diff = (g.logprob - w.logprob).abs();
            if diff > limit {
                return Err(format!(
                    "token {i} ({}): log-probability {} against {}, {diff} nats apart",
                    w.token, g.logprob, w.logprob
                ));
            }
            continue;
        }
        for token in [g.token, w.token] {
            let (Some(a), Some(b)) = (g.lp_of(token), w.lp_of(token)) else {
                return Err(format!(
                    "token {i}: {} against {}, and {token} is not among the most probable tokens \
                     of both runs: not a near tie",
                    g.token, w.token
                ));
            };
            if (a - b).abs() > limit {
                return Err(format!(
                    "token {i}: {} against {}, and the runs give {token} the log-probabilities {a} \
                     and {b}, {} nats apart: not a near tie",
                    g.token,
                    w.token,
                    (a - b).abs()
                ));
            }
        }
        return Ok(());
    }
    // The same tokens as far as the shorter goes: then it ended where the other went on. (After a
    // near tie each run goes its own way, to its own end.)
    if want.len() != got.len() {
        return Err(format!("{} tokens against {}", got.len(), want.len()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pick(token: u32, logprob: f32, top: &[(u32, f32)]) -> TokenPick {
        TokenPick { token, logprob, top: top.to_vec() }
    }

    #[test]
    fn runs_of_different_lengths_are_close_only_after_a_near_tie() {
        let same = [pick(3, -1.0, &[]), pick(5, -2.0, &[])];
        assert!(close(&same, &same[..1], 5e-2).unwrap_err().contains("2 tokens against 1"));
        assert!(close(&same, &[], 5e-2).is_err() && close(&[], &same, 5e-2).is_err());
        // Token 1 is a near tie, and one run ends soon after it.
        let long = [same[0].clone(), pick(5, -2.0, &[(6, -2.01)]), pick(7, -1.0, &[])];
        let short = [same[0].clone(), pick(6, -2.0, &[(5, -2.02)])];
        assert_eq!(close(&long, &short, 5e-2), Ok(()));
        let far = [same[0].clone(), pick(6, -1.0, &[(5, -2.5)])];
        assert!(close(&long, &far, 5e-2).unwrap_err().contains("not a near tie"));
    }

    #[test]
    fn equal_picks_within_the_limit_are_close() {
        let a = [pick(3, -1.0, &[(4, -1.5)]), pick(5, -2.0, &[])];
        let b = [pick(3, -1.01, &[(4, -1.52)]), pick(5, -2.03, &[])];
        assert!(close(&a, &b, 5e-2).is_ok());
        assert!(close(&a, &b, 1e-3).is_err());
    }

    #[test]
    fn a_near_tie_is_a_different_pick_of_the_same_distribution() {
        // Token 3 is at -1.00 and 4 at -1.02 in one run; the other run has 4 on
        // top at -1.01 and 3 at -1.03.
        let a = [pick(3, -1.00, &[(4, -1.02)]), pick(9, -0.1, &[])];
        let b = [pick(4, -1.01, &[(3, -1.03)]), pick(1, -5.0, &[])];
        assert!(close(&a, &b, 5e-2).is_ok(), "what follows a near tie is not compared");
    }

    #[test]
    fn another_distribution_is_not_a_near_tie() {
        // The other run puts token 3 far down: its top token has about the same
        // probability as ours, but the distributions are not the same.
        let a = [pick(3, -1.00, &[(4, -3.0)])];
        let b = [pick(4, -1.02, &[(3, -3.5)])];
        assert!(close(&a, &b, 5e-2).is_err());
        // A pick the other run does not list cannot be shown to be a near tie.
        let c = [pick(7, -1.0, &[])];
        assert!(close(&a, &c, 5e-2).is_err());
    }

    #[test]
    fn counts_and_empty_runs_are_refused() {
        let a = [pick(1, -1.0, &[])];
        assert!(close(&a, &[], 1.0).is_err());
        assert!(close(&[], &[], 1.0).is_err());
    }
}
