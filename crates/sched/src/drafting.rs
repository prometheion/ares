//! The draft policy of the rounds: what the model's drafters are worth and
//! cost, which windows a round verifies with whose drafts, and how far each
//! chain of links goes.
//!
//! The pieces are elsewhere in this crate: [`Acceptance`] and [`Confidence`]
//! say how often drafts come true, [`Curve`] what a chain of links takes on
//! the devices, [`choose`] picks the windows that raise a round's rate and
//! [`Confidence::need`] sets the bar a link must pass. [`Drafting`] ties them together
//! for the runtime, which keeps what belongs to a sequence (its own
//! acceptance, its offers, the rules of its request) and asks this for the
//! rest.

use crate::{Acceptance, Choice, Confidence, Curve, Load, Prices, Wish, choose, rate};

/// The drafters as the choice of a window and the step record number them:
/// the n-gram drafter, which costs nothing to ask, is 0; the model's drafters
/// follow from 1 in the model's order, each with the device time its drafts
/// cost.
pub const NGRAM: usize = 0;

/// What a round leaves of the measured acceptance of a model's drafter for a
/// sequence that was offered it and did not take it, and of the engine's: a
/// drafter that nobody asks measures nothing, and what it measured when it
/// was poor would keep it out for ever. The sequence's fades quickly (it is
/// the text that changed, usually), the engine's slowly.
pub const UNASKED_SEQUENCE: f64 = 0.995;
const UNASKED_ENGINE: f64 = 0.999;

/// What the engine knows of the model's drafters (the n-gram drafter, which
/// costs nothing, is none of them), and the bars and the worth of a token
/// the last round set.
#[derive(Clone, Debug)]
pub struct Drafting {
    /// Per model drafter: how its drafts have been accepted by every
    /// sequence, per position (where a new sequence's estimate starts), and
    /// by the probability it gave them (what a chain is cut by).
    pub engines: Vec<Acceptance>,
    pub confidences: Vec<Confidence>,
    /// Per model drafter: what a chain of so many links takes, from the
    /// milliseconds of the step that only drafts.
    pub chains: Vec<Curve>,
    /// Per model drafter, the bar of each link after the first, as the last
    /// round set them.
    pub needs: Vec<Vec<f32>>,
    /// Per model drafter, whether it ends its chains by the bars. One whose
    /// pass makes all of its drafts at once does not: its bars stand for no
    /// link that is left out, so the rows that verify its drafts are no price
    /// of theirs, and are paid for once, in the choice of the window.
    by_bars: Vec<bool>,
    /// What a token costs in milliseconds at the rate the last round was
    /// chosen for; 0 before any.
    pub token_ms: f64,
}

impl Drafting {
    /// The policy for a model drafter per item of `by_bars`, which says whether
    /// it ends its chains by bars, with windows of at most `window_rows` rows.
    pub fn new(by_bars: impl IntoIterator<Item = bool>, window_rows: u32) -> Self {
        let by_bars: Vec<bool> = by_bars.into_iter().collect();
        let drafters = by_bars.len();
        Self {
            by_bars,
            engines: (0..drafters).map(|_| Acceptance::new(window_rows as usize, 0.999)).collect(),
            confidences: (0..drafters).map(|_| Confidence::new(0.999)).collect(),
            chains: (0..drafters).map(|_| Curve::new()).collect(),
            needs: vec![Vec::new(); drafters],
            token_ms: 0.0,
        }
    }

    /// Per model drafter, how often the draft before each link leaves its
    /// chain above the link's bar, by the bars of the round before: among
    /// all drafts (how often the link is made, which is what asking for it
    /// costs) and among the drafts that are accepted (how often it is made
    /// when its row counts). The first link has no bar.
    pub fn passes(&self) -> Vec<Vec<(f64, f64)>> {
        self.needs
            .iter()
            .zip(&self.confidences)
            .map(|(needs, confidence)| {
                std::iter::once((1.0, 1.0))
                    .chain(needs.iter().map(|need| confidence.share_at_least((*need).into())))
                    .collect()
            })
            .collect()
    }

    /// The windows of a round: for each wish, whose drafts and how many, at
    /// the `step` prices, with `spare_rows` rows of drafts at most and the
    /// chains of the model's drafters paid for as `passes` says they go
    /// ([`Drafting::passes`]). Sets the worth of a token at the round's rate
    /// and the bars of the links of the next round's chains, whose windows
    /// have at most `window_rows` rows; `prior` is where a drafter's mean
    /// acceptance starts.
    pub fn choose_windows(
        &mut self,
        wishes: &[Wish<'_>],
        step: &dyn Fn(Load) -> Option<f64>,
        spare_rows: u32,
        passes: &[Vec<(f64, f64)>],
        prior: f64,
        window_rows: u32,
    ) -> Vec<Choice> {
        let chain = |drafter: usize, links: u32| {
            let count = self.chains.len();
            let plain = |d: usize| expected_chain_ms(&self.chains[d], &passes[d], links);
            if drafter == NGRAM || (count > 0 && drafter == 1 + 2 * count) {
                0.0
            } else if count > 0 && (1..=2 * count).contains(&drafter) {
                plain((drafter - 1) % count)
            } else {
                0.0
            }
        };
        let prices = Prices { step, chain: &chain, spare_rows };
        let mut choices = choose(wishes, &prices);
        // Where a chain of a drafter that makes its links one after the other
        // ends: one more link is made while the chance that its draft counts
        // (the reach of the chain so far, known to the drafter from its
        // probabilities, times the chance of a draft it has not made yet) is
        // worth the link's time, and its row's where the draft is verified,
        // at the rate this step is expected to have.
        let rate = rate(wishes, &prices, &choices);
        self.token_ms = if rate > 0.0 { 1.0 / rate } else { 0.0 };
        // What a row costs that makes the longest window one of so many rows, beside the other
        // windows of the step: its time, and the cells it reads. A step can cost much more from
        // one row on, where a launch ends, and the rows behind that one next to nothing. Such an
        // edge is not the price of the one row that reaches it: a chain that goes on goes on to
        // where its rows are cheapest on average.
        let longest = (0..choices.len()).max_by_key(|i| choices[*i].drafts);
        let beside = (0..choices.len()).filter(|i| Some(*i) != longest);
        let beside = beside.fold(Load::default(), |sum, i| sum.plus(choices[i].load(&wishes[i])));
        let row_ms = |window: u32| {
            let wish = &wishes[longest?];
            let of = |rows: u32| step(beside.plus(wish.load(None, rows - 1)));
            let before = of(window - 1)?;
            let upto = |rows: u32| Some((of(rows)? - before) / f64::from(rows - window + 1));
            let least =
                (window..=window_rows.max(window)).filter_map(upto).fold(f64::INFINITY, f64::min);
            Some(if least.is_finite() { least.max(0.0) } else { 0.0 })
        };
        for (d, needs) in self.needs.iter_mut().enumerate() {
            let curve = &self.chains[d];
            let confidence = &self.confidences[d];
            let upto = |links: u32| curve.ms(links).unwrap_or(0.0);
            let by_bars = self.by_bars[d];
            // The chains of a step make their links together, so a link is paid for by those
            // that go on to it: this one, and of the others as many as left the bar behind them
            // the last time.
            let chains = choices.iter().filter(|choice| choice.drafter == Some(d + 1)).count();
            let others = chains.saturating_sub(1) as f64;
            let go_on = |need: &f32| 1.0 + others * confidence.share_at_least((*need).into()).0;
            let sharing: Vec<f64> = needs.iter().map(go_on).collect();
            needs.clear();
            needs.extend(
                // Link `link + 1` has its draft in row `link + 2` of the window.
                (1..window_rows).map(|link| {
                    let sharing = sharing.get(link as usize - 1).copied();
                    let link_ms = (upto(link + 1) - upto(link)) / sharing.unwrap_or(1.0 + others);
                    let row_ms = if by_bars { row_ms(link + 2).unwrap_or(0.0) } else { 0.0 };
                    confidence.need(rate, link_ms, row_ms, prior) as f32
                }),
            );
        }
        self.ask_for_first_link(wishes, step, spare_rows, prior, rate, &mut choices);
        choices
    }

    /// The bars of drafter `d` for a sequence whose own drafts fared as `own`
    /// says, one for each link behind the first, `links` of them.
    ///
    /// The bars and what a probability is worth are those of all texts
    /// together. A draft the drafter is half sure of is right more often in a
    /// call of a tool, which it knows by heart, than in prose. So a sequence
    /// whose drafts are accepted more often than the drafter's are is let go
    /// on at a lower reach, and one whose are not at a higher one: by that
    /// ratio for each draft up to the link's own.
    pub fn bars_for(
        &self,
        d: usize,
        own: &Acceptance,
        start: f64,
        links: usize,
    ) -> impl Iterator<Item = f32> {
        let better = if self.by_bars[d] { own.against(&self.engines[d], start) } else { 1.0 };
        // Behind the first link's draft the second has the second of the chain.
        let powers =
            std::iter::successors(Some(better * better), move |power| Some(power * better));
        let needs = self.needs[d].iter().take(links);
        needs.zip(powers).map(|(need, power)| (f64::from(*need) / power) as f32)
    }

    /// Asks for a chain where the choice found that no window pays, but the
    /// first link does. The choice prices a draft as if it were verified
    /// whatever the drafter says of it; but once the link is made only a draft
    /// that is worth its row is, which is what [`Confidence::need`] counts. So
    /// a drafter that is right half of the time, and knows when, is worth
    /// asking where one that is always half sure is not. Its bars end the chain,
    /// and [`Drafting::shorten`] decides what is verified.
    ///
    /// What a probability is worth is known over all sequences. A sequence whose
    /// text the drafter is sure of and wrong about would be asked for at a loss,
    /// so its own first drafts must have been right often enough to pay for
    /// their row.
    ///
    /// Only for a sequence that drafts by itself: beside others the round is
    /// theirs too, and one that takes longer for a draft that may not be
    /// verified leaves a prompt that waits less of the time.
    fn ask_for_first_link(
        &self,
        wishes: &[Wish<'_>],
        step: &dyn Fn(Load) -> Option<f64>,
        spare_rows: u32,
        prior: f64,
        rate: f64,
        choices: &mut [Choice],
    ) {
        let offers = |wish: &Wish<'_>| wish.offers.iter().any(|offer| !offer.chances.is_empty());
        let mut asking = (0..wishes.len()).filter(|i| offers(&wishes[*i]));
        let (Some(i), None) = (asking.next(), asking.next()) else { return };
        if choices[i].drafter.is_some() || spare_rows == 0 {
            return;
        }
        let load = |choice: Choice| {
            let others = (0..wishes.len()).filter(|other| *other != i);
            others.fold(choice.load(&wishes[i]), |sum, i| sum.plus(choices[i].load(&wishes[i])))
        };
        let row = |choice| Some((step(load(choice))? - step(load(choices[i]))?).max(0.0));
        let pays = (0..self.by_bars.len()).find_map(|d| {
            let choice = Choice { drafter: Some(d + 1), drafts: 1 };
            let known = self.by_bars[d] && self.confidences[d].informed();
            let offer = wishes[i].offers.iter().find(|offer| known && offer.drafter == d + 1)?;
            let (first, link_ms, row_ms) =
                (offer.chances.first()?, self.chains[d].ms(1)?, row(choice)?);
            let need = self.confidences[d].need(rate, link_ms, row_ms, prior);
            (*first >= rate * row_ms && need < 1.0).then_some(choice)
        });
        if let Some(choice) = pays {
            choices[i] = choice;
        }
    }

    /// How many of the drafts a model's drafter has made for each wish the
    /// round verifies, now that its chains are paid for: as many as raise
    /// the round's rate at the `step` prices, with `spare_rows` rows of
    /// drafts at most. The worth of a token follows the rate.
    pub fn shorten(
        &mut self,
        wishes: &[Wish<'_>],
        step: &dyn Fn(Load) -> Option<f64>,
        spare_rows: u32,
    ) -> Vec<Choice> {
        let chain = |_: usize, _: u32| 0.0;
        let prices = Prices { step, chain: &chain, spare_rows };
        let choices = choose(wishes, &prices);
        let rate = rate(wishes, &prices, &choices);
        if rate > 0.0 {
            self.token_ms = 1.0 / rate;
        }
        choices
    }

    /// The model's drafters that no sequence asked in a round (`asked[d]`
    /// is false) fade towards what nothing was measured ([`UNASKED_SEQUENCE`]
    /// is the sequences' share of it).
    pub fn fade_unasked(&mut self, asked: &[bool]) {
        for (engine, asked) in self.engines.iter_mut().zip(asked) {
            if !asked {
                engine.fade(UNASKED_ENGINE);
            }
        }
    }
}

/// What a chain of `links` links of a model's drafter is expected to take:
/// link `j` costs what the curve says a chain of `j + 1` links takes over one
/// of `j`, and is made as often as the draft before it leaves the chain above
/// its bar (`passes[j]`; a drafter that knows its probabilities ends a chain
/// there). The price of the whole chain for a drafter that never ends one
/// early.
fn expected_chain_ms(chain: &Curve, passes: &[(f64, f64)], links: u32) -> f64 {
    let (mut ms, mut reach, mut before) = (0.0, 1.0, 0.0);
    for j in 0..links {
        let Some(upto) = chain.trial_ms(j + 1) else { return 0.0 };
        reach *= passes.get(j as usize).map_or(1.0, |(made, _)| *made);
        ms += reach * (upto - before);
        before = upto;
    }
    ms
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Estimate, Offer, PriceTable};

    /// What a step of `rows` rows costs: a millisecond a row, and 6 more from row `edge` on, as
    /// where a launch of the weights ends.
    fn edged(edge: u32) -> impl Fn(Load) -> Option<f64> {
        move |load| {
            let edge = if load.rows >= edge { 6.0 } else { 0.0 };
            Some(10.0 + f64::from(load.rows) + edge + 0.01 * load.cells as f64)
        }
    }

    /// The policy for one drafter that is right eight times in ten and takes 2 ms a link.
    fn policy(by_bars: bool) -> Drafting {
        let mut policy = Drafting::new([by_bars], 5);
        for i in 0..1000 {
            policy.confidences[0].all_made(&[0.8]);
            policy.confidences[0].observe(0.8, i % 5 != 0);
        }
        (1..5).for_each(|links| policy.chains[0].set(links, 2.0 * f64::from(links)));
        policy
    }

    /// The bars of links 2, 3 and 4 that `row_ms`, the price of the row of each, makes.
    fn bars(policy: &Drafting, row_ms: [f64; 3]) -> Vec<f32> {
        let rate = 1.0 / policy.token_ms;
        let bar = |row_ms| policy.confidences[0].need(rate, 2.0, row_ms, 0.6) as f32;
        row_ms.map(bar).to_vec()
    }

    #[test]
    fn the_bar_of_a_link_has_the_price_of_the_row_that_verifies_its_draft() {
        let mut policy = policy(true);
        let passes = policy.passes();
        let offers = [Offer::chain(1, &[0.8, 0.8, 0.8, 0.8])];
        // One sequence, whose rows read their 100 cells together: the newest token is row 1 of
        // the step, and the draft of link 3 row 4.
        let alone = [Wish { reads: 100, together: true, offers: &offers }];
        policy.choose_windows(&alone, &edged(4), 8, &passes, 0.6, 5);
        // The 6 ms of row 4 are shared with row 5, the window's last.
        assert_eq!(policy.needs[0][..3], bars(&policy, [1.0, 4.0, 1.0]));
        // Each row reads its cells by itself: a millisecond more for each.
        let apart = [Wish { reads: 100, together: false, offers: &offers }];
        policy.choose_windows(&apart, &edged(4), 8, &passes, 0.6, 5);
        assert_eq!(policy.needs[0][..3], bars(&policy, [2.0, 5.0, 2.0]));
        // Beside a sequence that drafts nothing every row is one further on.
        let two = [Wish { reads: 100, together: true, offers: &[] }, alone[0]];
        policy.choose_windows(&two, &edged(4), 8, &passes, 0.6, 5);
        assert_eq!(policy.needs[0][..3], bars(&policy, [3.0, 1.0, 1.0]));
        // A row that measured less than the one before it costs nothing, and brings nothing in.
        let falling = |load: Load| Some(20.0 - f64::from(load.rows));
        policy.choose_windows(&alone, &falling, 8, &passes, 0.6, 5);
        assert_eq!(policy.needs[0][..3], bars(&policy, [0.0; 3]));
    }

    #[test]
    fn a_drafter_that_knows_when_it_is_right_is_asked_where_no_window_pays() {
        // A step of one row takes 20 ms, a row more 8 and a link 2.4: a draft that is verified
        // whatever it is has to be right more than half of the time.
        let step = |load: Load| Some(12.0 + 8.0 * f64::from(load.rows));
        let offers = [Offer::chain(1, &[0.49])];
        let wishes = [Wish { reads: 0, together: true, offers: &offers }];
        let ask = |probs: [f32; 2], right: [bool; 2]| {
            let mut policy = Drafting::new([true], 5);
            policy.chains[0].set(1, 2.4);
            for i in 0..1000 {
                policy.confidences[0].all_made(&[probs[i % 2]]);
                policy.confidences[0].observe(probs[i % 2], right[i % 2]);
            }
            let passes = policy.passes();
            policy.choose_windows(&wishes, &step, 8, &passes, 0.6, 5)
        };
        // Right in one half of its drafts, and sure of those: one is made, and then judged.
        let sure = ask([0.95, 0.05], [true, false]);
        assert_eq!(sure, [Choice { drafter: Some(1), drafts: 1 }]);
        // As often right, and never surer of one than of the other: no draft is worth its row.
        let blind = ask([0.5, 0.5], [true, false]);
        assert_eq!(blind, [Choice { drafter: None, drafts: 0 }]);
    }

    #[test]
    fn a_drafter_without_bars_keeps_the_worth_of_its_drafts() {
        // Its links cost nothing, its rows much, and some of its drafts are hardly ever right. All
        // of them are made, so the ones behind those are offered at their whole worth.
        let mut policy = policy(false);
        for _ in 0..200 {
            policy.confidences[0].all_made(&[0.1]);
            policy.confidences[0].observe(0.1, false);
        }
        (1..5).for_each(|links| policy.chains[0].set(links, 2.0));
        let offers = [Offer::chain(1, &[0.8, 0.8, 0.8, 0.8])];
        let wishes = [Wish { reads: 100, together: true, offers: &offers }];
        let dear = |load: Load| Some(10.0 + 5.0 * f64::from(load.rows));
        let passes = policy.passes();
        policy.choose_windows(&wishes, &dear, 8, &passes, 0.6, 5);
        assert!(policy.passes()[0].iter().all(|(made, right)| (*made, *right) == (1.0, 1.0)));
    }

    /// The 27B on two cards: a launch of the weights for every eight rows, the second pair dear.
    fn launches(load: Load) -> Option<f64> {
        let ends = [(8, 3.0), (16, 15.0), (24, 1.0)];
        let ends = ends.iter().filter(|(rows, _)| load.rows > *rows).map(|(_, ms)| ms).sum::<f64>();
        Some(25.2 + 0.7 * f64::from(load.rows) + ends)
    }

    /// A drafter that is sure of eight drafts in ten and right in 19 of 20 of those.
    fn sure_drafter(window_rows: u32) -> Drafting {
        let mut policy = Drafting::new([true], window_rows);
        for i in 0..2000 {
            let sure = i % 5 != 0;
            policy.confidences[0].all_made(&[if sure { 0.95 } else { 0.3 }]);
            policy.confidences[0].observe(
                if sure { 0.95 } else { 0.3 },
                if sure { i % 20 != 1 } else { i % 25 == 0 },
            );
        }
        (1..window_rows).for_each(|links| policy.chains[0].set(links, 2.2 * f64::from(links)));
        policy
    }

    #[test]
    fn a_chain_of_sure_drafts_gets_as_far_as_the_window_chosen_for_it() {
        // Up to six windows of up to 8 rows: a step crosses the ends of two or three launches. The
        // window is chosen for what its rows bring together, and a chain whose drafts are right 19
        // times in 20 is not to end before it, at the row where a launch happens to end.
        let chances = [0.8; 7];
        let offers = [Offer::chain(1, &chances)];
        for sequences in 1..=6 {
            let mut policy = sure_drafter(8);
            let wishes = vec![Wish { reads: 0, together: true, offers: &offers }; sequences];
            let mut chosen = 0;
            // The bars know those of the round before.
            for _ in 0..3 {
                let passes = policy.passes();
                let choices = policy.choose_windows(&wishes, &launches, 64, &passes, 0.6, 8);
                chosen = choices.iter().map(|choice| choice.drafts as usize).max().unwrap();
            }
            let needs: Vec<f32> = [0.0].iter().chain(&policy.needs[0]).copied().collect();
            let chance = policy.confidences[0].chance(0.95);
            let links = crate::links_made([chance; 7], &needs);
            assert!(chosen > 0 && links >= chosen, "{sequences}: {links} links for {chosen}");
        }
    }

    #[test]
    fn a_link_is_paid_for_by_the_chains_that_go_on() {
        let offers = [Offer::chain(1, &[0.8, 0.8, 0.8])];
        let wish = Wish { reads: 0, together: true, offers: &offers };
        let flat = |_: Load| Some(20.0);
        let need = |policy: &Drafting, sharing: f64| {
            let rate = 1.0 / policy.token_ms;
            policy.confidences[0].need(rate, 2.2 / sharing, 0.0, 0.6) as f32
        };
        let mut policy = sure_drafter(4);
        let passes = policy.passes();
        // Nothing is known of the round before: both chains go on.
        policy.choose_windows(&[wish, wish], &flat, 64, &passes, 0.6, 4);
        assert_eq!(policy.needs[0][0], need(&policy, 2.0));
        // Of the drafts eight in ten left this bar behind them.
        policy.needs[0] = vec![0.5; 3];
        policy.choose_windows(&[wish, wish], &flat, 64, &passes, 0.6, 4);
        let sure = policy.confidences[0].share_at_least(0.5).0;
        assert!((0.75..0.85).contains(&sure), "{sure}");
        assert_eq!(policy.needs[0][0], need(&policy, 1.0 + sure));
        // Alone a chain pays the whole link.
        policy.choose_windows(&[wish], &flat, 64, &passes, 0.6, 4);
        assert_eq!(policy.needs[0][0], need(&policy, 1.0));
    }

    #[test]
    fn the_bars_of_a_sequence_follow_how_its_own_drafts_fare() {
        // Over all texts half of the drafts at each position are right.
        let mut policy = policy(true);
        (0..2000).for_each(|i| policy.engines[0].observe(1, i % 2));
        (0..2000).for_each(|i| policy.engines[0].observe(3, 1 + 2 * (i % 2)));
        policy.needs[0] = vec![0.4, 0.4, 1.2, 0.4];
        let bars = |policy: &Drafting, own: &Acceptance, links: usize| -> Vec<f32> {
            policy.bars_for(0, own, 0.6, links).collect()
        };
        // Nothing is known of a sequence: the bars are everybody's, as many as it has links.
        let mut own = Acceptance::new(5, 0.95);
        assert_eq!(bars(&policy, &own, 3), policy.needs[0][..3]);
        assert_eq!(bars(&policy, &own, 1), policy.needs[0][..1]);
        // Its drafts are all right: every link pays at a lower reach than for the others, and the
        // further back the lower.
        (0..40).for_each(|_| own.observe(3, 3));
        let easy = bars(&policy, &own, 3);
        assert!(easy[0] < 0.4 && easy[1] < easy[0] && easy[2] < 1.0, "{easy:?}");
        // Behind the first link's draft the second has the second of the chain: the ratio squared.
        let better = own.against(&policy.engines[0], 0.6);
        assert!((f64::from(easy[0]) - 0.4 / better.powi(2)).abs() < 1e-6, "{easy:?}");
        // The drafts of another are all wrong: no link behind the first pays.
        own = Acceptance::new(5, 0.95);
        (0..40).for_each(|_| own.observe(1, 0));
        assert!(bars(&policy, &own, 3).iter().all(|bar| *bar > 1.0));
        // A drafter that ends no chain by bars has the ones it was given.
        policy.by_bars[0] = false;
        assert_eq!(bars(&policy, &own, 4), policy.needs[0][..4]);
    }

    #[test]
    fn a_burst_of_dear_steps_starts_no_drafts_that_pay_only_against_it() {
        // Four sequences of a mixture on one card: a step of their four rows takes 22 ms and each
        // row more 3.5. A draft of one of them, right eight times in ten, brings 4.8 tokens in
        // 28 ms, less than four in 22.
        let mut table = PriceTable::with_estimate(Estimate::Mean);
        (4..=8).for_each(|rows| table.measured(rows, 22.0 + 3.5 * f64::from(rows - 4)));
        let step = |table: &mut PriceTable, ms| table.observe(Load { rows: 4, cells: 0 }, ms);
        (0..32).for_each(|_| step(&mut table, 22.0));
        // Eight steps in a row miss more experts. Against these alone the draft would pay, and
        // while it is made no step says that they are over.
        (0..8).for_each(|_| step(&mut table, 25.5));
        let offers = [Offer::chain(1, &[0.8, 0.8, 0.8])];
        let quiet = Wish { reads: 0, together: true, offers: &[] };
        let wishes = [Wish { offers: &offers, ..quiet }, quiet, quiet, quiet];
        let mut policy = sure_drafter(4);
        let passes = policy.passes();
        let price = |load: Load| table.trial_ms(load);
        let choices = policy.choose_windows(&wishes, &price, 4, &passes, 0.6, 4);
        assert!(choices.iter().all(|choice| choice.drafter.is_none()), "{choices:?}");
        // Steps that stay dear are followed.
        (0..32).for_each(|_| step(&mut table, 27.0));
        let price = |load: Load| table.trial_ms(load);
        let choices = policy.choose_windows(&wishes, &price, 4, &passes, 0.6, 4);
        assert_eq!(choices[0].drafter, Some(1));
    }

    #[test]
    fn a_first_link_is_asked_for_only_where_it_can_pay() {
        // A row more costs a third of the step it joins: at the offer's chance no window pays, but
        // with only the sure drafts verified the first link does.
        let step = |load: Load| Some(10.0 + 5.0 * f64::from(load.rows));
        let offers = [Offer::chain(1, &[0.45])];
        let wish = Wish { reads: 0, together: true, offers: &offers };
        let empty = [Offer::chain(1, &[])];
        let quiet = Wish { reads: 0, together: true, offers: &empty };
        let asked = |policy: &mut Drafting, wishes: &[Wish<'_>], spare: u32| -> Vec<u32> {
            let passes = policy.passes();
            let choices = policy.choose_windows(wishes, &step, spare, &passes, 0.6, 4);
            choices.iter().map(|choice| choice.drafts).collect()
        };
        let mut policy = sure_drafter(4);
        assert_eq!(asked(&mut policy, &[wish], 8), [1]);
        // Beside a sequence that offers nothing too, which is asked for nothing itself. The step
        // has two tokens then, so the draft has to be better.
        let better = [Offer::chain(1, &[0.6])];
        let better = Wish { reads: 0, together: true, offers: &better };
        assert_eq!(asked(&mut policy, &[quiet, better], 8), [0, 1]);
        assert_eq!(asked(&mut policy, &[quiet, wish], 8), [0, 0]);
        assert_eq!(asked(&mut policy, &[quiet], 8), [0]);
        // Not beside another that drafts, nor without a row for it.
        assert_eq!(asked(&mut policy, &[better, better], 8), [0, 0]);
        assert_eq!(asked(&mut policy, &[wish], 0), [0]);
        // Of a drafter no draft of which was verified nothing says that it knows.
        let mut unknown = Drafting::new([true], 4);
        unknown.confidences[0].all_made(&[0.95; 100]);
        (1..4).for_each(|links| unknown.chains[0].set(links, 2.2 * f64::from(links)));
        assert_eq!(asked(&mut unknown, &[wish], 8), [0]);
        // A drafter that makes all of its drafts in one pass is chosen by its window alone.
        policy.by_bars[0] = false;
        assert_eq!(asked(&mut policy, &[wish], 8), [0]);
        policy.by_bars[0] = true;
        // The link is paid for: at 9 ms it does not pay.
        policy.chains[0].set(1, 9.0);
        assert_eq!(asked(&mut policy, &[wish], 8), [0]);
    }

    /// A sequence that writes a text the drafter is right about `right[0]` of the time where it is
    /// sure (seven drafts in ten) and `right[1]` where it is not, one draft a round at most.
    struct Writer {
        policy: Drafting,
        own: Acceptance,
        random: u64,
    }

    impl Writer {
        /// `rounds` rounds of a step of `step` prices: in how many the drafter was asked, and the
        /// longest stretch in which it was not.
        fn write(&mut self, right: [f64; 2], rounds: u32) -> (u32, u32) {
            let step = |load: Load| Some(14.0 + 6.0 * f64::from(load.rows));
            let mut unit = || {
                self.random ^= self.random << 13;
                self.random ^= self.random >> 7;
                self.random ^= self.random << 17;
                (self.random >> 11) as f64 / (1u64 << 53) as f64
            };
            let (mut asked, mut silent, mut longest) = (0, 0, 0);
            for _ in 0..rounds {
                let mut chances = Vec::new();
                self.own.rates(&self.policy.engines[0], 0.6, 1, &mut chances);
                let offers = [Offer::chain(1, &chances)];
                let wishes = [Wish { reads: 0, together: true, offers: &offers }];
                let passes = self.policy.passes();
                let choice = self.policy.choose_windows(&wishes, &step, 1, &passes, 0.6, 2)[0];
                if choice.drafter.is_none() {
                    self.own.fade(UNASKED_SEQUENCE);
                    self.policy.fade_unasked(&[false]);
                    silent += 1;
                    longest = longest.max(silent);
                    continue;
                }
                (asked, silent) = (asked + 1, 0);
                let sure = unit() < 0.7;
                let p = if sure { 0.95 } else { 0.3 };
                let is_right = unit() < right[usize::from(!sure)];
                self.policy.confidences[0].all_made(&[p]);
                let made = [self.policy.confidences[0].chance(p)];
                let offers = [Offer::chain(1, &made)];
                let wishes = [Wish { reads: 0, together: true, offers: &offers }];
                if self.policy.shorten(&wishes, &step, 1)[0].drafts == 1 {
                    self.own.observe(1, usize::from(is_right));
                    self.policy.engines[0].observe(1, usize::from(is_right));
                    self.policy.confidences[0].observe(p, is_right);
                }
            }
            (asked, longest)
        }
    }

    #[test]
    fn a_text_the_drafter_is_wrong_about_ends_its_drafts_for_that_text_alone() {
        let mut policy = Drafting::new([true], 2);
        policy.chains[0].set(1, 2.4);
        let mut writer =
            Writer { policy, own: Acceptance::new(2, 0.95), random: 88172645463325252 };
        let (asked, _) = writer.write([0.95, 0.2], 2000);
        assert!(asked > 1900, "asked in {asked} of 2000 rounds of a good text");
        // As sure as before and right three times in twenty: hardly asked, though over all it
        // has made most drafts of its probability were right.
        let (asked, _) = writer.write([0.15, 0.1], 1000);
        assert!(asked < 150, "asked in {asked} of 1000 rounds of a text it is wrong about");
        // The next text is a good one again, and within some hundred tokens it is asked again.
        let (_, silent) = writer.write([0.95, 0.2], 400);
        assert!(silent < 250, "not asked for {silent} rounds behind it");
        let (asked, silent) = writer.write([0.95, 0.2], 1000);
        assert!(asked > 900 && silent < 50, "asked in {asked} of 1000 rounds, {silent} without");
    }
}
