//! What a step costs, as a table.
//!
//! The weight kernels of a device take their rows in launches of a fixed
//! width, and the price of a step is flat inside a launch and steps up at its
//! edge: the 27B on an RTX 4070 and an RTX 3060 reads its weights in 25.4 ms
//! for 8 rows and in 31.0 for 16, and a ninth row is a second launch for a
//! share of the matrices. A line `base + per_row * rows` cannot say that, and
//! the choice of how many draft rows to verify turns on exactly that edge. So
//! the price of a step is a table by number of rows ([`PriceTable`]), plus a
//! term for the context the rows read.
//!
//! The table is kept true by the steps that run, and it is built so that no
//! size can be priced out for good ([`Curve`]):
//!
//! - **A size's price is the mean of its last eight measurements without the
//!   largest** (the smallest of up to three). Other work on the machine only
//!   ever adds to a step, so one late step in eight moves nothing. It is a
//!   mean and not a median because some of what a step takes belongs to it
//!   and comes unevenly: a model that fetches experts has steps that miss
//!   some and take several times as long, more often the more rows they
//!   carry, and the tokens per millisecond of a size are its tokens over its
//!   mean time. A size that changed is followed as its measurements are
//!   replaced, wholly after eight.
//! - **A size that has not run for [`OLD`] measurements of the table is old.**
//!   What it cost then says little about now (tiers that warmed up, a machine
//!   that was busy), so its price is held between the prices of the nearest
//!   sizes on either side that are current (fewer rows do not cost more, more
//!   rows do not cost less), and whoever chooses a window is told the price
//!   to *try* it at ([`Curve::trial_ms`]): that of the nearest smaller size
//!   that is current. An old size is therefore chosen again as soon as its
//!   rows could pay at all, the step that runs measures it, and that
//!   measurement stands beside the old price, the smaller of the two being
//!   the price. It is tried once more, so that one late step among the two
//!   does not waste the turn.
//!
//! Together: one late step does nothing; a price that is too high for any
//! reason (two late steps close together, a first measurement on cold tiers,
//! a busy stretch) is tried again after [`OLD`] measurements and corrected by
//! one step; and trying costs at most two steps per size and [`OLD`] steps,
//! which also bring the tokens their rows verify.
//!
//! A model whose steps wait for what they fetch (experts that no tier of
//! VRAM holds) has a dearest step that is not late: it is the step that
//! fetched, and the rows that fetched are what a size costs. Its prices take
//! the plain mean ([`Estimate::Mean`]); the rules for old sizes are the same.
//! For rounds that mean is over the last 32 ([`KEPT_OF_BURSTS`]): such steps
//! come in bursts, and a round that drafts leaves the price of the plain step
//! as the last burst had it.
//!
//! Between two measured row counts the price is interpolated, below the
//! smallest it is the smallest, above the largest it goes on with the slope of
//! the last two. A row count that has never been measured is therefore
//! priced from its neighbours, and the first step of that size corrects it.
//! The measurements at load ([`PriceTable::measured`]) are the first entries:
//! they give every size a price before a request runs, taken together under
//! the same conditions, and are corrected like any other. They also say what
//! the rows cost with next to no context, so what a step takes beyond them is
//! what its cells cost ([`PriceTable::per_cell_ms`]).

use std::collections::{BTreeMap, VecDeque};

use crate::timing::{ContextFit, ExcessFit, Load};

/// How many measurements of a count are kept.
const KEPT: usize = 8;

/// The same for the rounds of a model whose steps wait for what they fetch.
/// What a step misses goes with the text, so dear steps come together: the
/// plain steps of the 35B with four sequences took 23.3 ms, and the means of
/// eight in a row were 1.8 ms apart, of what a draft is chosen by. The windows
/// get drafts when the plain step looks dear, and while they do it does not
/// run and stays as dear as its last measurements were. Over eight of them it
/// was believed 6.6 % too dear in the rounds that drafted, over 32 it was 0.5 %
/// too cheap.
const KEPT_OF_BURSTS: usize = 32;

/// After this many measurements of a curve without one of its own, a count's
/// price is old: held between its neighbours', and tried again by whoever
/// chooses.
pub const OLD: u64 = 256;

/// A step that took more than this many times its price is late: other work
/// on the machine, not the step. It says nothing about what a cell costs.
const LATE: f64 = 2.0;

/// How the measurements of a count make its price.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Estimate {
    /// The mean of the last eight without the largest: one step that other
    /// work on the machine held up moves nothing.
    #[default]
    WithoutLargest,
    /// The plain mean: for a model whose steps wait for what they fetch, where
    /// the dearest step is the size's own cost.
    Mean,
}

/// What was measured of one count.
#[derive(Clone, Debug)]
struct Point {
    /// The last measurements, oldest first.
    samples: VecDeque<f64>,
    /// The measurements of the curve before the newest of this count.
    at: u64,
    /// The count was old and has been measured once since: it is tried once
    /// more.
    again: bool,
}

impl Point {
    fn of(ms: f64, at: u64) -> Self {
        Self { samples: VecDeque::from([ms]), at, again: false }
    }

    /// One more measurement, of which the last `kept` stay.
    fn push(&mut self, ms: f64, kept: usize) {
        if self.samples.len() == kept {
            self.samples.pop_front();
        }
        self.samples.push_back(ms);
    }

    /// The smallest of up to three measurements (an old price and the trials
    /// beside it), and from four on their mean as `estimate` says.
    fn price(&self, estimate: Estimate) -> f64 {
        let (samples, len) = (&self.samples, self.samples.len());
        let (smallest, largest) = samples
            .iter()
            .fold((f64::INFINITY, 0.0f64), |(low, high), ms| (low.min(*ms), high.max(*ms)));
        if len <= 3 {
            return smallest;
        }
        let sum = samples.iter().sum::<f64>();
        match estimate {
            Estimate::WithoutLargest => (sum - largest) / (len - 1) as f64,
            Estimate::Mean => sum / len as f64,
        }
    }
}

/// A price by a count (rows of a step, links of a chain), measured at some
/// counts and interpolated between them, that follows the measurements and
/// gives up on none of its counts (see the module).
#[derive(Clone, Debug)]
pub struct Curve {
    points: BTreeMap<u32, Point>,
    /// The measurements taken.
    seen: u64,
    estimate: Estimate,
    /// How many measurements of a count are kept.
    kept: usize,
}

impl Default for Curve {
    fn default() -> Self {
        Self::new()
    }
}

impl Curve {
    pub fn new() -> Self {
        Self::with_estimate(Estimate::default())
    }

    /// A curve whose measurements make a price as `estimate` says.
    pub fn with_estimate(estimate: Estimate) -> Self {
        Self { points: BTreeMap::new(), seen: 0, estimate, kept: KEPT }
    }

    /// The measured counts and their prices.
    pub fn points(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.points.iter().map(|(n, point)| (*n, self.price_of(*n, point)))
    }

    fn is_old(&self, point: &Point) -> bool {
        self.seen - point.at > OLD
    }

    /// Whether `n` is tried again at [`Curve::trial_ms`]: its price is old,
    /// or it was never measured, or it was old and has been measured once.
    fn is_due(&self, n: u32) -> bool {
        self.points.get(&n).is_none_or(|point| point.again || self.is_old(point))
    }

    /// The price of the nearest count below `n` that is current.
    fn current_below(&self, n: u32) -> Option<f64> {
        let mut below = self.points.range(..n).rev();
        below.find(|(_, point)| !self.is_old(point)).map(|(_, point)| point.price(self.estimate))
    }

    /// The price of a measured count: its own while it is current, and held
    /// between the nearest current counts on either side when it is old.
    fn price_of(&self, n: u32, point: &Point) -> f64 {
        let price = point.price(self.estimate);
        if !self.is_old(point) {
            return price;
        }
        let mut above = self.points.range(n + 1..);
        let above = above
            .find(|(_, point)| !self.is_old(point))
            .map(|(_, point)| point.price(self.estimate));
        let floor = self.current_below(n).unwrap_or(0.0);
        price.min(above.unwrap_or(f64::INFINITY)).max(floor)
    }

    /// Sets the price of `n` to `ms`, whatever it was: a measurement that is
    /// known to be clean (taken at load, with nothing else running).
    pub fn set(&mut self, n: u32, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.points.insert(n, Point::of(ms, self.seen));
        }
    }

    /// A measurement of `n`.
    pub fn observe(&mut self, n: u32, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let seen = self.seen;
        self.seen += 1;
        let old = self.points.get(&n).filter(|point| self.is_old(point));
        let old = old.map(|point| self.price_of(n, point));
        match (self.points.get_mut(&n), old) {
            (None, _) => {
                self.points.insert(n, Point::of(ms, seen));
            }
            // Its old price stands as one measurement beside the new one, and
            // the smaller of the two is the price: a late step cannot raise
            // it, and a machine that got faster lowers it at once.
            (Some(point), Some(old)) => {
                *point = Point { again: true, ..Point::of(old, seen) };
                point.push(ms, self.kept);
            }
            (Some(point), None) => {
                point.push(ms, self.kept);
                point.at = seen;
                point.again = false;
            }
        }
    }

    /// The price of `n`, or `None` before anything was measured.
    pub fn ms(&self, n: u32) -> Option<f64> {
        let price = |(&a, point): (&u32, &Point)| (a, self.price_of(a, point));
        let below = self.points.range(..=n).next_back().map(price);
        let above = self.points.range(n..).next().map(price);
        match (below, above) {
            (None, None) => None,
            // Below the smallest count.
            (None, Some((_, p))) => Some(p),
            (Some((a, pa)), Some((b, pb))) => {
                Some(if a == b { pa } else { pa + (pb - pa) * f64::from(n - a) / f64::from(b - a) })
            }
            // Above the largest: the slope of the last two.
            (Some((b, pb)), None) => {
                let before = self.points.range(..b).next_back().map(price);
                let slope = before.map_or(0.0, |(a, pa)| ((pb - pa) / f64::from(b - a)).max(0.0));
                Some(pb + slope * f64::from(n - b))
            }
        }
    }

    /// Makes every price measured so far old, as if [`OLD`] measurements had
    /// passed without one of it: for a change that the owner knows makes them
    /// say little about the steps from now on. Each count is then tried again
    /// at [`Curve::trial_ms`] as soon as it could pay, and its next
    /// measurement stands beside the old price.
    pub fn age(&mut self) {
        self.seen += OLD + 1;
    }

    /// The price to try `n` at: its price, and for a count that is due (its
    /// price is old, or it was never measured, or it was old and has been
    /// measured once) no more than the price of the nearest smaller
    /// count that is current. Whoever chooses by this price takes such a
    /// count whenever it could pay at all, and the step that runs measures
    /// it.
    pub fn trial_ms(&self, n: u32) -> Option<f64> {
        let price = self.ms(n)?;
        if !self.is_due(n) {
            return Some(price);
        }
        Some(self.current_below(n).map_or(price, |below| price.min(below)))
    }
}

/// How much a step before the last weighs against it in the fit of what a
/// cell costs: the fit remembers about the last 50 steps.
const DECAY: f64 = 0.98;

/// The price of a step: by its rows, and by the cells its rows read.
///
/// A table is of one kind of step. Rounds and steps for prompts have one each
/// in the runtime: a cell costs a row that reads it alone (a rider, a node of a
/// draft tree) about fifteen times what it costs one of the hundreds of rows
/// of a prompt that read it together, so one term over both is wrong for both,
/// and changes with whichever ran last.
#[derive(Clone, Debug)]
pub struct PriceTable {
    rows: Curve,
    /// What the load measured of each size, for the context term: empty for
    /// a model whose steps wait for what they fetch, whose steps take longer
    /// than the load's for other reasons than their cells.
    load: Curve,
    /// The context term where the load measured the rows: what steps took
    /// beyond it, by the cells they read.
    excess: ExcessFit,
    /// The context term without the load's measurement: fitted with the rows
    /// over the steps that ran. `None`: no such term ([`PriceTable::for_prompts`]).
    context: Option<ContextFit>,
}

impl Default for PriceTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PriceTable {
    pub fn new() -> Self {
        Self::with_estimate(Estimate::default())
    }

    /// A table whose rows are priced as `estimate` says ([`Estimate::Mean`]
    /// for a model whose steps wait for what they fetch).
    pub fn with_estimate(estimate: Estimate) -> Self {
        let kept = match estimate {
            Estimate::WithoutLargest => KEPT,
            Estimate::Mean => KEPT_OF_BURSTS,
        };
        Self {
            rows: Curve { kept, ..Curve::with_estimate(estimate) },
            load: Curve::new(),
            excess: ExcessFit::new(DECAY),
            context: Some(ContextFit::new(DECAY)),
        }
    }

    /// A table of the steps for prompts, whose rows are priced as `estimate`
    /// says. A model whose steps wait for what they fetch runs few of them, and
    /// a fit of three numbers over the first few reads what one of them waited
    /// for as the cost of its cells; that cost is small beside the waiting, and
    /// the rows' own price has it. Its sizes are not weighed against each other
    /// from round to round, so few of their measurements are enough.
    pub fn for_prompts(estimate: Estimate) -> Self {
        let table = Self { rows: Curve::with_estimate(estimate), ..Self::with_estimate(estimate) };
        match estimate {
            Estimate::WithoutLargest => table,
            Estimate::Mean => Self { context: None, ..table },
        }
    }

    /// The price of a step of `rows` rows measured at load, with next to no
    /// context and nothing else running. Replaces what the table had.
    pub fn measured(&mut self, rows: u32, ms: f64) {
        self.rows.set(rows, ms);
        if self.rows.estimate == Estimate::WithoutLargest {
            self.load.set(rows, ms);
        }
    }

    /// Makes the price of every row count old ([`Curve::age`]): the tiers of
    /// experts were filled after the prices were measured at load, on cold
    /// tiers where every size is too dear, so that each size is tried again
    /// from the first steps on instead of after [`OLD`] of them.
    pub fn age(&mut self) {
        self.rows.age();
    }

    /// Milliseconds a cell that the rows read adds: what attention costs per
    /// cell, from the steps that ran (0 until they tell).
    pub fn per_cell_ms(&self) -> f64 {
        if self.load.points.is_empty() {
            let fit = self.context.as_ref().and_then(ContextFit::fit);
            fit.map_or(0.0, |(_, _, per_cell)| per_cell)
        } else {
            self.excess.per_cell_ms()
        }
    }

    /// The measured steps: rows and milliseconds with next to no context.
    pub fn points(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.rows.points()
    }

    /// A step that carried `load` took `ms` milliseconds.
    pub fn observe(&mut self, load: Load, ms: f64) {
        if !ms.is_finite() || ms < 0.0 || load.rows == 0 {
            return;
        }
        let expected = self.ms(load);
        // The rows' own price is what is left when the context is taken out.
        let own = ms - self.per_cell_ms() * load.cells as f64;
        self.rows.observe(load.rows, own.max(0.0));
        // The context term is fitted to the steps as they were, against what
        // their rows took at load, or with rows and cells as separate terms
        // where the load's price is no measure. A late step is not one of
        // them: the fits are of least squares, and a step ten times too long
        // would be read as ten times the cost of its cells. The rows' own price
        // forgets a late step by its rule; the fits never see one.
        if expected.is_none_or(|expected| ms <= LATE * expected) {
            if let Some(at_load) = self.load.ms(load.rows) {
                self.excess.observe(load, ms - at_load);
            } else if let Some(context) = &mut self.context {
                context.observe(load, ms);
            }
        }
    }

    /// The price of a step that carries `load`, or `None` before anything was
    /// measured.
    pub fn ms(&self, load: Load) -> Option<f64> {
        Some(self.rows.ms(load.rows)? + self.per_cell_ms() * load.cells as f64)
    }

    /// The price to try a step that carries `load` at: [`PriceTable::ms`],
    /// with the rows at [`Curve::trial_ms`]. For the choice of a window, and
    /// of the rows of a step for prompts.
    pub fn trial_ms(&self, load: Load) -> Option<f64> {
        Some(self.rows.trial_ms(load.rows)? + self.per_cell_ms() * load.cells as f64)
    }

    /// The price of `rows` rows with no context, or `None` before anything
    /// was measured.
    #[cfg(test)]
    fn rows_ms(&self, rows: u32) -> Option<f64> {
        self.rows.ms(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 27B on the two cards: a pass over the weights per launch of 8 rows.
    fn weights_ms(rows: u32) -> f64 {
        let launches = f64::from(rows.div_ceil(8));
        23.4 + 2.0 * (launches - 1.0) + 0.15 * f64::from(rows)
    }

    #[test]
    fn a_table_keeps_the_step_at_the_edge_of_a_launch_that_a_line_loses() {
        let mut table = PriceTable::new();
        for rows in 1..=24 {
            table.measured(rows, weights_ms(rows));
        }
        let at = |rows: u32| table.rows_ms(rows).unwrap();
        // Flat inside a launch except for the rows, a step at the ninth row.
        assert!((at(9) - at(8) - (2.0 + 0.15)).abs() < 1e-9);
        assert!((at(16) - at(9) - 7.0 * 0.15).abs() < 1e-9);
        // A line through the same points puts the ninth row between the two.
        let (first, last) = (at(1), at(24));
        let line = |rows: u32| first + (last - first) * f64::from(rows - 1) / 23.0;
        assert!((line(9) - at(9)).abs() > 0.5, "the line is off by {}", line(9) - at(9));
    }

    #[test]
    fn counts_between_two_measurements_are_interpolated_and_the_ends_are_extended() {
        let mut curve = Curve::new();
        assert_eq!(curve.ms(5), None);
        curve.set(8, 25.0);
        assert_eq!(curve.ms(1), Some(25.0), "one point is flat");
        assert_eq!(curve.ms(100), Some(25.0));
        curve.set(16, 31.0);
        curve.set(64, 70.0);
        assert_eq!(curve.ms(4), Some(25.0), "below the smallest it is the smallest");
        assert_eq!(curve.ms(12), Some(28.0));
        assert_eq!(curve.ms(16), Some(31.0));
        // Above the largest, the slope of the last two: 39 ms over 48 rows.
        assert!((curve.ms(112).unwrap() - (70.0 + 39.0)).abs() < 1e-9);
    }

    #[test]
    fn running_steps_correct_a_row_count_and_leave_the_others() {
        let mut table = PriceTable::new();
        for rows in [1, 8, 9, 16] {
            table.measured(rows, weights_ms(rows));
        }
        let before = table.rows_ms(8).unwrap();
        // The cards are slower than they were at load: every step of 8 rows
        // takes 4 ms more.
        for _ in 0..40 {
            table.observe(Load::chunk(0, 8), before + 4.0);
        }
        assert!((table.rows_ms(8).unwrap() - (before + 4.0)).abs() < 0.05);
        assert_eq!(table.rows_ms(9), Some(weights_ms(9)));
        // A row count nobody measured is priced from its neighbours until a
        // step of that size runs.
        assert!(table.rows_ms(12).unwrap() > weights_ms(9));
        table.observe(Load::chunk(0, 12), 40.0);
        assert!((table.rows_ms(12).unwrap() - 40.0).abs() < 1e-3);
    }

    #[test]
    fn the_context_a_row_reads_is_a_term_of_its_own() {
        let mut table = PriceTable::new();
        for rows in [1, 8, 64] {
            table.measured(rows, 30.0 + 1.0 * f64::from(rows));
        }
        let truth = |load: Load| 30.0 + load.rows as f64 + 4e-6 * load.cells as f64;
        // Steps of several sizes at several depths.
        for context in [0u64, 10_000, 50_000, 120_000, 200_000] {
            for rows in [1u32, 8, 16, 64] {
                let load = Load::chunk(context, rows);
                for _ in 0..12 {
                    table.observe(load, truth(load));
                }
            }
        }
        assert!((table.per_cell_ms() - 4e-6).abs() < 4e-7, "{}", table.per_cell_ms());
        let deep = Load::chunk(150_000, 8);
        let got = table.ms(deep).unwrap();
        assert!((got - truth(deep)).abs() / truth(deep) < 0.05, "{got} against {}", truth(deep));
    }

    /// What the steps of the 27B take on an RTX 4070 and an RTX 3060: a round
    /// by its rows and the passes over the cells before its windows, a step for
    /// prompts by its rows and all the cells they read together.
    fn round_ms(load: Load) -> f64 {
        weights_ms(load.rows) + 2e-4 * load.cells as f64
    }

    fn prompt_ms(load: Load) -> f64 {
        162.0 + 0.39 * f64::from(load.rows) + 1.1e-5 * load.cells as f64
    }

    #[test]
    fn one_table_of_rounds_and_prompt_steps_is_wrong_for_both_and_two_are_right() {
        // Two sequences generate at 16K cells, in trees, and a prompt is read
        // beside them from 8K cells on, 256 rows a step.
        let table = || {
            let mut table = PriceTable::new();
            for rows in 1..=16 {
                table.measured(rows, weights_ms(rows));
            }
            for rows in [128, 256, 512] {
                table.measured(rows, prompt_ms(Load { rows, cells: 0 }));
            }
            table
        };
        // The cost of a cell to a round and to a step for prompts, in ms.
        let (mut shared, mut rounds, mut prompts) = (table(), table(), table());
        for turn in 0..40u64 {
            for round in 0..4u32 {
                let rows = 2 + (turn as u32 * 3 + round * 5) % 14;
                let load = Load::window(16_000 + 20 * turn, rows, false);
                shared.observe(load, round_ms(load));
                rounds.observe(load, round_ms(load));
            }
            let load = Load::chunk(8_000 + 256 * turn, 256);
            shared.observe(load, prompt_ms(load));
            prompts.observe(load, prompt_ms(load));
        }
        // The rows that did not run: a tree of 16 rows, a whole prompt step.
        let (tree, whole) = (Load::window(30_000, 16, false), Load::chunk(20_000, 512));
        let off = |table: &PriceTable, load, ms: f64| table.ms(load).unwrap() / ms - 1.0;
        assert!(off(&rounds, tree, round_ms(tree)).abs() < 0.02);
        assert!(off(&prompts, whole, prompt_ms(whole)).abs() < 0.02);
        assert!(off(&shared, tree, round_ms(tree)) < -0.5);
    }

    #[test]
    fn what_a_cell_costs_is_told_by_steps_of_one_size_and_depth() {
        let mut table = PriceTable::new();
        for rows in 1..=16 {
            table.measured(rows, weights_ms(rows));
        }
        // One request at 32K cells whose windows are chains of eight rows.
        for step in 0..20u64 {
            let load = Load::window(32_000 + 5 * step, 8, true);
            table.observe(load, round_ms(load));
        }
        assert!((table.per_cell_ms() / 2e-4 - 1.0).abs() < 0.07, "{}", table.per_cell_ms());
        // So a tree of the same rows, which has not run, has its own price:
        // 45 ms more than the chain.
        let (chain, tree) = (Load::window(32_100, 8, true), Load::window(32_100, 8, false));
        let (chain, more) = (table.ms(chain).unwrap(), round_ms(tree) - round_ms(chain));
        assert!((table.ms(tree).unwrap() - chain) / more > 0.9);
    }

    #[test]
    fn what_a_round_takes_beyond_its_cells_does_not_make_a_tree_dear() {
        let mut table = PriceTable::new();
        for rows in 1..=16 {
            table.measured(rows, weights_ms(rows));
        }
        // One request at 4K cells whose windows are chains of eight rows, which
        // take 1.5 ms more than at load beside their cells. A chain reads its
        // cells once, 0.8 ms of them, so the 1.5 would be read as cells and
        // counted eight times over in a tree.
        for step in 0..20u64 {
            let load = Load::window(4_000 + 5 * step, 8, true);
            table.observe(load, round_ms(load) + 1.5);
        }
        let tree = Load::window(4_100, 8, false);
        let (priced, takes) = (table.ms(tree).unwrap(), round_ms(tree) + 1.5);
        assert!(priced > weights_ms(8) && priced <= takes, "{priced} for {takes}");
    }

    #[test]
    fn steps_that_wait_for_what_they_fetch_say_nothing_of_cells_against_the_load() {
        // Every step takes 20 ms more than at load, for experts.
        let mut table = PriceTable::with_estimate(Estimate::Mean);
        for rows in [1, 8, 16] {
            table.measured(rows, weights_ms(rows));
        }
        for _ in 0..20 {
            let load = Load::chunk(1_000, 8);
            table.observe(load, weights_ms(8) + 20.0);
        }
        assert_eq!(table.per_cell_ms(), 0.0);
    }

    #[test]
    fn what_the_prompts_of_a_mixture_wait_for_does_not_make_their_cells_dear() {
        // The first prompts of a mixture, whose steps waited for experts as
        // the load's did not.
        let run = |mut table: PriceTable| {
            for (rows, ms) in [(1, 10.0), (8, 20.0), (64, 70.0), (256, 138.0), (512, 198.0)] {
                table.measured(rows, ms);
            }
            for (context, rows, ms) in [(500, 200, 180.0), (800, 60, 120.0), (3000, 100, 160.0)] {
                table.observe(Load::chunk(context, rows), ms);
            }
            table.ms(Load::chunk(6000, 512)).unwrap()
        };
        // Fitted over three steps, their wait is the cost of cells.
        assert!(run(PriceTable::with_estimate(Estimate::Mean)) > 450.0);
        assert_eq!(run(PriceTable::for_prompts(Estimate::Mean)), 198.0);
    }

    #[test]
    fn a_late_step_does_not_move_a_price_and_a_real_change_is_followed() {
        let mut curve = Curve::new();
        curve.set(4, 25.0);
        for _ in 0..8 {
            curve.observe(4, 25.0);
        }
        // One step in which the machine did something else, a hundred times
        // too long: nothing moves, for as long as it is among the last eight.
        curve.observe(4, 2500.0);
        for _ in 0..7 {
            assert_eq!(curve.ms(4), Some(25.0));
            curve.observe(4, 25.0);
        }
        // Two of them close together do move it, by the smaller one's share
        // of seven steps, until they are eight steps back.
        curve.observe(4, 900.0);
        curve.observe(4, 725.0);
        assert_eq!(curve.ms(4), Some(125.0));
        for _ in 0..7 {
            curve.observe(4, 25.0);
        }
        assert_eq!(curve.ms(4), Some(25.0));
        // Steps that take 32 ms from now on move the price with each of them
        // and are the price after eight.
        curve.observe(4, 32.0);
        assert_eq!(curve.ms(4), Some(25.0));
        curve.observe(4, 32.0);
        assert_eq!(curve.ms(4), Some(26.0));
        for _ in 0..6 {
            curve.observe(4, 32.0);
        }
        assert_eq!(curve.ms(4), Some(32.0));
    }

    #[test]
    fn a_count_that_does_not_run_is_tried_again_at_the_price_of_one_that_does() {
        // Measured at load on cold tiers: 35.5 ms for a row, 49.4 for two,
        // 93 for three.
        let mut curve = Curve::new();
        for (rows, ms) in [(1, 35.5), (2, 49.4), (3, 93.0)] {
            curve.set(rows, ms);
        }
        // Only steps of one row run, and warm they take 22 ms.
        for _ in 0..OLD {
            curve.observe(1, 22.0);
        }
        // The other counts are current for a while: they are tried at their
        // prices.
        assert_eq!(curve.ms(1), Some(22.0));
        assert_eq!((curve.ms(2), curve.trial_ms(2)), (Some(49.4), Some(49.4)));
        assert!(!curve.is_due(2));
        // One more and they are old: tried at the price of the row that runs.
        curve.observe(1, 22.0);
        assert!(curve.is_due(2) && curve.is_due(3) && !curve.is_due(1));
        assert_eq!((curve.ms(2), curve.ms(3)), (Some(49.4), Some(93.0)));
        assert_eq!((curve.trial_ms(2), curve.trial_ms(3)), (Some(22.0), Some(22.0)));
        // The step that tries two rows measures 27 ms: that is its price, and
        // three rows are tried at it.
        curve.observe(2, 27.0);
        assert_eq!((curve.ms(2), curve.trial_ms(2)), (Some(27.0), Some(22.0)));
        curve.observe(2, 27.5);
        assert_eq!((curve.ms(2), curve.trial_ms(2)), (Some(27.0), Some(27.0)));
        assert_eq!(curve.trial_ms(3), Some(27.0));
        // A trial that happens to be late does not raise an old price, and
        // the count is tried once more.
        curve.observe(3, 4000.0);
        assert_eq!((curve.ms(3), curve.trial_ms(3)), (Some(93.0), Some(27.0)));
        curve.observe(3, 31.0);
        assert_eq!((curve.ms(3), curve.trial_ms(3)), (Some(31.0), Some(31.0)));
    }

    #[test]
    fn an_old_price_is_held_between_its_current_neighbours() {
        let mut curve = Curve::new();
        for (rows, ms) in [(1, 20.0), (2, 900.0), (4, 5.0), (8, 30.0)] {
            curve.set(rows, ms);
        }
        for _ in 0..=OLD / 2 {
            curve.observe(1, 20.0);
            curve.observe(8, 30.0);
        }
        // Two rows do not cost more than eight, four not less than one.
        assert_eq!((curve.ms(2), curve.ms(4)), (Some(30.0), Some(20.0)));
        assert_eq!(curve.ms(3), Some(25.0), "between them, interpolated");
        assert_eq!(
            curve.points().collect::<Vec<_>>(),
            [(1, 20.0), (2, 30.0), (4, 20.0), (8, 30.0)]
        );
    }

    #[test]
    fn no_count_stays_priced_out() {
        // A count whose price is a hundred times too high for whatever reason
        // (here: four late steps in a row) and is not chosen any more.
        let mut curve = Curve::new();
        for rows in 1..=4 {
            curve.set(rows, 25.0 + f64::from(rows));
        }
        for _ in 0..4 {
            curve.observe(4, 2900.0);
        }
        assert!(curve.ms(4).unwrap() > 2000.0);
        // Whoever chooses takes four rows when they cost less than 40 ms, and
        // one row otherwise. The steps cost what they really cost.
        let mut chosen_at = None;
        for step in 0..2 * OLD {
            if curve.trial_ms(4).unwrap() < 40.0 {
                chosen_at.get_or_insert(step);
                curve.observe(4, 29.0);
            } else {
                curve.observe(1, 26.0);
            }
        }
        // It is tried once it is old, and from then on it is chosen at its price.
        assert_eq!(chosen_at, Some(OLD));
        assert_eq!((curve.ms(4), curve.trial_ms(4)), (Some(29.0), Some(29.0)));
    }

    #[test]
    fn late_steps_do_not_reach_the_context_term() {
        let mut table = PriceTable::new();
        for rows in [1, 8] {
            table.measured(rows, 30.0 + f64::from(rows));
        }
        let truth = |load: Load| 30.0 + load.rows as f64 + 4e-6 * load.cells as f64;
        // Steps at several depths, and every eleventh is late by 250 ms.
        let mut step = 0;
        for _ in 0..12 {
            for context in [0u64, 10_000, 50_000, 120_000, 200_000] {
                for rows in [1u32, 8] {
                    let load = Load::chunk(context, rows);
                    step += 1;
                    table.observe(load, truth(load) + if step % 11 == 0 { 250.0 } else { 0.0 });
                }
            }
        }
        assert!((table.per_cell_ms() - 4e-6).abs() < 4e-7, "{}", table.per_cell_ms());
        for rows in [1, 8] {
            let price = table.rows_ms(rows).unwrap();
            assert!((price - (30.0 + f64::from(rows))).abs() < 0.5, "{rows} rows: {price}");
        }
    }

    #[test]
    fn steps_that_wait_for_what_they_fetch_are_priced_by_the_plain_mean() {
        // A window of four rows on tiers that do not hold a text: one step in
        // four fetches and takes 120 ms, the others 30.
        let mut trimmed = Curve::new();
        let mut plain = Curve::with_estimate(Estimate::Mean);
        for step in 0..16 {
            let ms = if step % 4 == 3 { 120.0 } else { 30.0 };
            trimmed.observe(4, ms);
            plain.observe(4, ms);
        }
        // Without the largest the fetch is gone from the price; the plain
        // mean is what the size gives its tokens over.
        assert!((trimmed.ms(4).unwrap() - (30.0 * 6.0 + 120.0) / 7.0).abs() < 1e-9);
        assert!((plain.ms(4).unwrap() - 52.5).abs() < 1e-9);
    }

    #[test]
    fn the_rounds_of_a_mixture_remember_more_than_one_burst_and_its_prompts_do_not() {
        let after_a_burst = |mut table: PriceTable| {
            let mut step = |ms| table.observe(Load { rows: 4, cells: 0 }, ms);
            (0..40).for_each(|_| step(22.0));
            (0..8).for_each(|_| step(26.0));
            table.rows_ms(4).unwrap()
        };
        assert_eq!(after_a_burst(PriceTable::with_estimate(Estimate::Mean)), 23.0);
        assert_eq!(after_a_burst(PriceTable::for_prompts(Estimate::Mean)), 26.0);
        // Steps that wait for nothing differ by what else the machine does, not in bursts.
        assert_eq!(after_a_burst(PriceTable::new()), 26.0);
    }

    #[test]
    fn aged_prices_are_tried_again_from_the_next_steps() {
        // Measured at load on cold tiers (Flash-Next on the RTX 4070 and RTX
        // 3060, 2026-11-27): a window of two rows nearly four times a row.
        let mut table = PriceTable::new();
        for (rows, ms) in [(1, 30.9), (2, 114.8), (3, 135.2), (4, 81.7)] {
            table.measured(rows, ms);
        }
        let trial = |table: &PriceTable, rows| table.rows.trial_ms(rows).unwrap();
        assert_eq!(trial(&table, 2), 114.8);
        // The tiers were filled: every price is old, and the first step of a
        // row prices a window of two at that row's price.
        table.age();
        table.observe(Load::chunk(0, 1), 16.0);
        assert_eq!(table.rows_ms(1), Some(16.0));
        assert_eq!(trial(&table, 2), 16.0);
        assert_eq!(trial(&table, 4), 16.0);
        // A window that runs is measured; its warm price replaces the cold one.
        table.observe(Load::chunk(0, 2), 18.0);
        assert_eq!(table.rows_ms(2), Some(18.0));
    }

    #[test]
    fn nonsense_is_not_a_measurement() {
        let mut table = PriceTable::new();
        table.observe(Load::chunk(0, 4), f64::NAN);
        table.observe(Load::chunk(0, 4), -3.0);
        table.observe(Load { rows: 0, cells: 0 }, 5.0);
        assert_eq!(table.points().count(), 0);
        assert_eq!(table.ms(Load::chunk(0, 4)), None);
    }
}
