//! What a drafter's own probability says about a draft.
//!
//! A drafter that picks from a distribution knows how sure it was of each
//! pick: the probability it gave the token. How often a draft of probability
//! `p` is then accepted is not `p` (the drafter is a smaller model, its
//! probability is taken over a part of the vocabulary, the verifying row may
//! sample), so it is measured: [`Confidence`] counts, by probability, how the
//! drafts that were verified came out, and [`Confidence::chance`] is the
//! chance of a draft given its probability. Before anything is measured the
//! chance is the probability itself, and each range of probabilities moves
//! from there to what was observed, as [`Acceptance`](crate::Acceptance) does
//! by position.
//!
//! The chance is what a chain is cut by. The rule is the one the windows are
//! chosen by, tokens per millisecond of the whole step: one more link of a
//! chain is worth the chance that its draft and every draft before it are
//! accepted, and costs its time; it is made when that raises the rate of the
//! step. The chances of the drafts already made are known from their
//! probabilities, so their product, the *reach* of the chain, is known when
//! the next link is decided; the next draft's own chance is not, and stands
//! for what the drafts came to so far. Once the link is made its chance is
//! known too, and only a draft that is worth the row that verifies it is
//! verified. So link `j` is made when the mean over the drafts of
//! `max(0, reach * chance - rate * row)` is at least `rate * ms(j)`, which
//! [`Confidence::need`] turns into a bar on the reach. Where a row more
//! costs nothing that is `reach * mean >= rate * ms(j)`; where it costs as
//! much as a link, a chain that only makes drafts nobody will verify ends
//! sooner. Nothing in it is a number of its own: the rate and the prices are
//! the step's, the chances are measured.

use crate::draft::BELIEF;

/// The ranges the probabilities are counted in: `[i / BINS, (i + 1) / BINS)`.
pub const BINS: usize = 16;

/// How the drafts of a drafter came out, by the probability it gave them.
#[derive(Clone, Debug)]
pub struct Confidence {
    tested: [f64; BINS],
    accepted: [f64; BINS],
    /// The drafts made, verified or not, by range. They forget together: a range that is hit
    /// seldom would otherwise come to weigh as much as one that is hit often.
    made: [f64; BINS],
    /// What an observation leaves of the counts of its range, and a draft that is made of the
    /// counts of all of them.
    keep: f64,
}

impl Confidence {
    /// An account that forgets: each observation multiplies the counts of
    /// its range by `keep` (1: never).
    pub fn new(keep: f64) -> Self {
        Self { tested: [0.0; BINS], accepted: [0.0; BINS], made: [0.0; BINS], keep }
    }

    /// Whether any draft was verified whose drafter gave its probability: the
    /// drafter knows then where its chains end ([`Confidence::need`]).
    pub fn informed(&self) -> bool {
        self.tested.iter().any(|tested| *tested > 0.0)
    }

    /// The range of `p`. A probability that is not a number is in the lowest.
    pub fn bin(p: f32) -> usize {
        if p.is_nan() { 0 } else { ((p.clamp(0.0, 1.0) * BINS as f32) as usize).min(BINS - 1) }
    }

    /// The drafter made drafts of the probabilities `probs`, whether or not
    /// they are verified: how often its drafts are how sure.
    pub fn all_made(&mut self, probs: &[f32]) {
        for p in probs {
            self.made.iter_mut().for_each(|made| *made *= self.keep);
            self.made[Self::bin(*p)] += 1.0;
        }
    }

    /// A draft of probability `p` was verified (every draft before it had
    /// been accepted) and was accepted or not.
    pub fn observe(&mut self, p: f32, accepted: bool) {
        let bin = Self::bin(p);
        self.tested[bin] = self.tested[bin] * self.keep + 1.0;
        self.accepted[bin] = self.accepted[bin] * self.keep + f64::from(u8::from(accepted));
    }

    /// The chance of a draft in range `bin`: what was observed, from the
    /// middle of the range where nothing was.
    fn of(&self, bin: usize) -> f64 {
        let belief = (bin as f64 + 0.5) / BINS as f64;
        (self.accepted[bin] + BELIEF * belief) / (self.tested[bin] + BELIEF)
    }

    /// The chance that a draft of probability `p` is accepted, given that
    /// the drafts before it were.
    pub fn chance(&self, p: f32) -> f64 {
        self.of(Self::bin(p))
    }

    /// The chance of every range, for a drafter that cuts its own chain.
    pub fn chances(&self) -> [f32; BINS] {
        std::array::from_fn(|bin| self.of(bin) as f32)
    }

    /// The reach a chain needs for one more link to pay, in a step that makes
    /// `rate` tokens per millisecond: the link takes `link_ms`, and the row
    /// that verifies its draft `row_ms`, spent only on a draft worth it. A
    /// chain whose reach (the product of the chances of its drafts so far) is
    /// below it ends. Above 1 the link cannot pay whatever came before.
    /// `start` is the chance of a draft before any was verified.
    ///
    /// The drafts worth their row are those of the ranges with the best
    /// chances, down to some range. For each such cut the reach at which its
    /// drafts pay for the link and their rows is a quotient, and the least of
    /// them is the bar: the reach where the best cut just pays.
    pub fn need(&self, rate: f64, link_ms: f64, row_ms: f64, start: f64) -> f64 {
        let all = self.made.iter().sum::<f64>() + BELIEF;
        // The share of the drafts in each range and how many of all are right there; and
        // the belief, which weighs as its drafts would.
        let mut ranges: Vec<(f64, f64)> = (0..BINS)
            .map(|bin| (self.made[bin] / all, self.made[bin] / all * self.of(bin)))
            .collect();
        ranges.push((BELIEF / all, BELIEF * start / all));
        ranges.retain(|(share, right)| *share > 0.0 && *right > 0.0);
        ranges.sort_by(|a, b| (b.1 / b.0).total_cmp(&(a.1 / a.0)));
        let (mut share, mut right, mut least) = (0.0, 0.0, f64::INFINITY);
        for (of_all, are_right) in ranges {
            share += of_all;
            right += are_right;
            least = f64::min(least, rate * (link_ms + row_ms * share) / right);
        }
        least
    }

    /// How often a draft leaves its chain above a bar: the share of the
    /// drafts whose chance is at least `chance`, among those that were made
    /// and among those of them that are right. 1 where none was made.
    /// The first says how often the link behind a draft is made, the second
    /// how often it is made behind a draft that was right.
    pub fn share_at_least(&self, chance: f64) -> (f64, f64) {
        let share = |count: &dyn Fn(usize) -> f64| {
            let all: f64 = (0..BINS).map(count).sum();
            let above: f64 = (0..BINS).filter(|bin| self.of(*bin) >= chance).map(count).sum();
            if all > 0.0 { above / all } else { 1.0 }
        };
        (share(&|bin| self.made[bin]), share(&|bin| self.made[bin] * self.of(bin)))
    }
}

/// How many links of a chain are made: link 0 always, and link `j` while the
/// reach after the links before it is at least `needs[j]`. `chances` are the
/// chances of the drafts in order ([`Confidence::chance`] of their
/// probabilities); the chain has `needs.len()` links at most. This is the
/// rule a drafter applies as it goes; here for whoever knows all the
/// chances at once.
pub fn links_made(chances: impl IntoIterator<Item = f64>, needs: &[f32]) -> usize {
    let mut reach = 1.0;
    let mut made = 0;
    for (j, chance) in chances.into_iter().enumerate().take(needs.len()) {
        if j > 0 && reach < f64::from(needs[j]) {
            break;
        }
        made += 1;
        reach *= chance;
    }
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chance_starts_at_the_probability_and_follows_what_is_observed() {
        let mut seen = Confidence::new(1.0);
        // Nothing measured: the middle of the range.
        assert!(!seen.informed());
        assert_eq!(seen.chance(0.97), 15.5 / 16.0);
        assert_eq!(seen.chance(0.30), 4.5 / 16.0);
        // Drafts the drafter gave 0.3 are accepted three times in four, and
        // drafts it was sure of nine times in ten.
        for i in 0..400 {
            seen.all_made(&[0.30]);
            seen.observe(0.30, i % 4 != 0);
            seen.all_made(&[0.97]);
            seen.observe(0.97, i % 10 != 0);
        }
        assert!((seen.chance(0.30) - 0.75).abs() < 0.01, "{}", seen.chance(0.30));
        assert!((seen.chance(0.97) - 0.90).abs() < 0.01, "{}", seen.chance(0.97));
        // A range nothing fell into keeps its start; the table is the same numbers.
        assert_eq!(seen.chance(0.55), 8.5 / 16.0);
        assert_eq!(seen.chances()[4], seen.chance(0.30) as f32);
        // Half of the drafts have a chance of 0.8 and more, and 360 of the
        // 660 that were accepted; all have one of 0.7.
        assert_eq!(Confidence::new(1.0).share_at_least(0.5), (1.0, 1.0));
        let (made, right) = seen.share_at_least(0.8);
        assert_eq!(made, 0.5);
        assert!((right - 360.0 / 660.0).abs() < 0.01, "{right}");
        assert_eq!(seen.share_at_least(0.7), (1.0, 1.0));
        // The ends, and a probability that is none.
        assert_eq!((Confidence::bin(0.0), Confidence::bin(1.0), Confidence::bin(7.0)), (0, 15, 15));
        assert_eq!((Confidence::bin(-1.0), Confidence::bin(f32::NAN)), (0, 0));
    }

    #[test]
    fn counts_forget_so_the_chances_follow_the_text() {
        let mut seen = Confidence::new(0.98);
        for _ in 0..300 {
            seen.observe(0.9, true);
        }
        assert!(seen.chance(0.9) > 0.95);
        for _ in 0..300 {
            seen.observe(0.9, false);
        }
        assert!(seen.chance(0.9) < 0.05, "{}", seen.chance(0.9));
    }

    #[test]
    fn a_chain_ends_where_one_more_link_does_not_pay() {
        // A step that makes 0.08 tokens per millisecond, a link of 1.5 ms,
        // drafts that are accepted 0.75 of the time on average: a link pays
        // while the chain reaches it with a chance of 0.16.
        // The rows that verify them cost nothing.
        let unseen = Confidence::new(1.0);
        let bar = unseen.need(0.08, 1.5, 0.0, 0.75);
        assert!((bar - 0.16).abs() < 1e-12);
        let needs = [0.0, bar as f32, bar as f32, bar as f32, bar as f32];
        // Sure of every draft: the whole chain.
        assert_eq!(links_made([0.95; 5], &needs), 5);
        // Unsure of the first: 0.15 is below the bar, the chain is one link.
        assert_eq!(links_made([0.15, 0.95, 0.95, 0.95, 0.95], &needs), 1);
        // The reach is a product: 0.9 * 0.5 * 0.5 is 0.225 and carries a
        // fourth link, and with 0.6 after it 0.135 does not carry a fifth.
        assert_eq!(links_made([0.9, 0.5, 0.5, 0.6, 0.9], &needs), 4);
        // A dear link (15 ms) pays only behind drafts that are almost
        // certain, and one that costs more than a token never.
        let dear = unseen.need(0.045, 15.0, 0.0, 0.75) as f32;
        assert_eq!(links_made([0.95, 0.9, 0.95], &[0.0, dear, dear]), 2);
        assert_eq!(links_made([0.85, 0.95, 0.95], &[0.0, dear, dear]), 1);
        let never = unseen.need(0.045, 30.0, 0.0, 0.75) as f32;
        assert!(never > 1.0);
        assert_eq!(links_made([1.0, 1.0, 1.0], &[0.0, never, never]), 1);
        // The first link is not the chain's to refuse, and no chain is
        // longer than it was asked to be.
        assert_eq!(links_made([0.0, 0.0], &[9.0, 9.0]), 1);
        assert_eq!(links_made([1.0; 9], &[0.0, 0.0]), 2);
        assert_eq!(unseen.need(0.08, 1.5, 0.0, 0.0), f64::INFINITY);
    }

    #[test]
    fn a_link_pays_for_the_rows_its_drafts_are_verified_with() {
        // Half of the drafts are right nine times in ten, half one time in ten.
        let mut seen = Confidence::new(1.0);
        for i in 0..100_000 {
            seen.all_made(&[0.97]);
            seen.observe(0.97, i % 10 != 0);
            seen.all_made(&[0.10]);
            seen.observe(0.10, i % 10 == 0);
        }
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-3, "{a} is not {b}");
        // Rows that cost nothing: every draft is verified, half of them are right.
        close(seen.need(0.05, 2.0, 0.0, 0.5), 0.05 * 2.0 / 0.5);
        // A row of 3 ms at this rate is worth 0.15 tokens: more than the poor drafts
        // bring. Only the good half takes rows, and the link costs all the chains.
        close(seen.need(0.05, 2.0, 3.0, 0.5), 0.05 * (2.0 + 3.0 * 0.5) / 0.45);
        // The bar is where the best use of the drafts just pays.
        for row_ms in [0.0, 0.5, 3.0, 10.0] {
            let bar = seen.need(0.05, 2.0, row_ms, 0.5);
            let worth = |chance: f64| 0.5 * f64::max(0.0, bar * chance - 0.05 * row_ms);
            close(worth(0.9) + worth(0.1), 0.05 * 2.0);
        }
    }

    #[test]
    fn the_shares_are_those_of_the_drafts_made_however_long_a_server_runs() {
        // One draft in ten is unsure, and is not worth its row: it is never verified.
        let mut seen = Confidence::new(0.999);
        let mut bars = Vec::new();
        for i in 0..100_000 {
            let sure = i % 10 != 0;
            seen.all_made(&[if sure { 0.97 } else { 0.10 }]);
            if sure {
                seen.observe(0.97, i % 7 != 0);
            } else if i % 1000 == 0 {
                seen.observe(0.10, false);
            }
            if [2_000, 20_000, 99_990].contains(&i) {
                let (made, _) = seen.share_at_least(0.5);
                assert!((made - 0.9).abs() < 0.01, "{made} of the drafts are sure after {i}");
                bars.push(seen.need(0.05, 2.0, 3.0, 0.5));
            }
        }
        assert!((bars[0] - bars[2]).abs() < 0.02 * bars[0], "{bars:?}");
    }

    #[test]
    fn the_shares_follow_the_text() {
        let mut seen = Confidence::new(0.999);
        for _ in 0..20_000 {
            seen.all_made(&[0.97]);
            seen.observe(0.97, true);
        }
        assert!(seen.share_at_least(0.5).0 > 0.99);
        // Three thousand drafts of another text later the first is hardly in them.
        for _ in 0..3_000 {
            seen.all_made(&[0.10]);
        }
        assert!(seen.share_at_least(0.5).0 < 0.06, "{}", seen.share_at_least(0.5).0);
    }
}
