//! What a step costs.

/// What a step carries, as far as its cost goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Load {
    /// The rows of the step.
    pub rows: u32,
    /// The cells the rows read through attention, summed over the rows: for
    /// dense attention a row at position `p` reads `p` cells. See
    /// [`Load::chunk`].
    pub cells: u64,
}

impl Load {
    /// The load of `rows` consecutive rows of one sequence that start at
    /// position `context`: row `i` reads the `context + i` cells before it.
    pub fn chunk(context: u64, rows: u32) -> Self {
        let n = u64::from(rows);
        Self { rows, cells: n * context + n * n.saturating_sub(1) / 2 }
    }

    /// The load of a window of `rows` rows of one sequence whose attention
    /// reads `reads` cells: once for all of them when the rows are read
    /// `together` (a chain under dense attention: its rows follow each other
    /// and share one pass over the cells before them), and for every row again
    /// when they are not (a draft tree, whose rows see different ancestors; a
    /// sparse attention, where each row selects its own cells).
    pub fn window(reads: u64, rows: u32, together: bool) -> Self {
        Self { rows, cells: if together { reads } else { reads * u64::from(rows) } }
    }

    /// The load of two parts of one step together.
    pub fn plus(self, other: Load) -> Self {
        Self { rows: self.rows + other.rows, cells: self.cells + other.cells }
    }
}

/// The fit of a step's time as `base + per_row * rows + per_cell * cells`
/// milliseconds, kept for its context term ([`crate::PriceTable`] prices the
/// rows by its own table).
///
/// Decode is bound by reading the weights once per step, whatever the number
/// of rows; every row adds compute on top, and attention adds to each row what
/// its context costs. So a chunk of a prompt at 100 000 tokens costs more than
/// the same chunk at 1 000, and a long chunk costs a quadratic in its length
/// (SGLang fits that quadratic to a warm-up; here the same three numbers are
/// fitted to the steps that ran). The term per cell can only be told from the
/// other two by fitting all three. The fit forgets old steps gradually,
/// because the numbers move with what else the machine is doing.
#[derive(Clone, Debug)]
pub(crate) struct ContextFit {
    decay: f64,
    weight: f64,
    sum_x: f64,
    sum_c: f64,
    sum_y: f64,
    sum_xx: f64,
    sum_xc: f64,
    sum_cc: f64,
    sum_xy: f64,
    sum_cy: f64,
}

/// A variance below this share of the squared mean is no variation at all.
const FLAT: f64 = 1e-6;

impl ContextFit {
    /// A fit that weighs each step `decay` times the step after it
    /// (0 < `decay` <= 1; 0.98 remembers about the last 50 steps).
    pub(crate) fn new(decay: f64) -> Self {
        assert!(decay > 0.0 && decay <= 1.0, "decay must be in (0, 1]");
        Self {
            decay,
            weight: 0.0,
            sum_x: 0.0,
            sum_c: 0.0,
            sum_y: 0.0,
            sum_xx: 0.0,
            sum_xc: 0.0,
            sum_cc: 0.0,
            sum_xy: 0.0,
            sum_cy: 0.0,
        }
    }

    /// Records that a step that carried `load` took `ms` milliseconds.
    pub(crate) fn observe(&mut self, load: Load, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let x = f64::from(load.rows);
        let c = load.cells as f64;
        for sum in [
            &mut self.weight,
            &mut self.sum_x,
            &mut self.sum_c,
            &mut self.sum_y,
            &mut self.sum_xx,
            &mut self.sum_xc,
            &mut self.sum_cc,
            &mut self.sum_xy,
            &mut self.sum_cy,
        ] {
            *sum *= self.decay;
        }
        self.weight += 1.0;
        self.sum_x += x;
        self.sum_c += c;
        self.sum_y += ms;
        self.sum_xx += x * x;
        self.sum_xc += x * c;
        self.sum_cc += c * c;
        self.sum_xy += x * ms;
        self.sum_cy += c * ms;
    }

    /// The line over rows alone, `(base, per_row)` in milliseconds, in which
    /// the context of the observed steps is folded into both numbers; `None`
    /// before any step was seen.
    ///
    /// While all observed steps had (nearly) the same number of rows the
    /// slope is unknown; then the whole time is attributed to the rows, which
    /// overestimates the cost of adding rows and keeps decisions cautious
    /// until a differently sized step has run.
    fn line(&self) -> Option<(f64, f64)> {
        if self.weight <= 0.0 {
            return None;
        }
        let mean_x = self.sum_x / self.weight;
        let mean_y = self.sum_y / self.weight;
        let var_x = self.sum_xx / self.weight - mean_x * mean_x;
        if var_x < FLAT * mean_x.max(1.0).powi(2) {
            return Some((0.0, mean_y / mean_x.max(1.0)));
        }
        let cov = self.sum_xy / self.weight - mean_x * mean_y;
        let per_row = (cov / var_x).max(0.0);
        let base = (mean_y - per_row * mean_x).max(0.0);
        Some((base, per_row))
    }

    /// The fitted terms `(base, per_row, per_cell)` in milliseconds, or
    /// `None` before any step was seen.
    ///
    /// No number is ever negative. Where the steps seen so far cannot tell
    /// two terms apart, the simpler model is returned:
    ///
    /// - cells that did not vary, or varied only in step with the rows (one
    ///   sequence at one depth), give the line over rows with `per_cell` 0:
    ///   the context is inside the other two numbers, which is right for
    ///   steps like the ones seen and unknown for others;
    /// - rows that did not vary while cells did give `base` 0 and everything
    ///   that is not attention on the rows, the same caution as in the line.
    pub(crate) fn fit(&self) -> Option<(f64, f64, f64)> {
        let (line_base, line_per_row) = self.line()?;
        let line = (line_base, line_per_row, 0.0);
        let w = self.weight;
        let (mean_x, mean_c, mean_y) = (self.sum_x / w, self.sum_c / w, self.sum_y / w);
        let var_x = self.sum_xx / w - mean_x * mean_x;
        let var_c = self.sum_cc / w - mean_c * mean_c;
        if var_c < FLAT * mean_c.max(1.0).powi(2) {
            return Some(line);
        }
        let cov_cy = self.sum_cy / w - mean_c * mean_y;
        if var_x < FLAT * mean_x.max(1.0).powi(2) {
            let per_cell = (cov_cy / var_c).max(0.0);
            let rest = (mean_y - per_cell * mean_c).max(0.0);
            return Some((0.0, rest / mean_x.max(1.0), per_cell));
        }
        let cov_xc = self.sum_xc / w - mean_x * mean_c;
        let cov_xy = self.sum_xy / w - mean_x * mean_y;
        let det = var_x * var_c - cov_xc * cov_xc;
        // Rows and cells that move together leave one direction unknown.
        if det < 1e-4 * var_x * var_c {
            return Some(line);
        }
        let per_row = (cov_xy * var_c - cov_cy * cov_xc) / det;
        let per_cell = (cov_cy * var_x - cov_xy * cov_xc) / det;
        if per_cell <= 0.0 {
            return Some(line);
        }
        if per_row < 0.0 {
            // All of the slope is context: the fit over cells alone.
            let per_cell = (cov_cy / var_c).max(0.0);
            return Some(((mean_y - per_cell * mean_c).max(0.0), 0.0, per_cell));
        }
        let base = (mean_y - per_row * mean_x - per_cell * mean_c).max(0.0);
        Some((base, per_row, per_cell))
    }
}

/// The cells a row has to read before what a step took beyond the load's price
/// is as much the cells' as the load's own error: a step counts for the cost of
/// a cell in full where it reads many more cells than this for each of its rows,
/// and hardly where it reads fewer.
///
/// The rows count, not the readings: a chain reads its cells once for all of its
/// rows ([`Load::window`]), so one of eight rows is damped by half at 8K cells,
/// where a tree is at 1K. A round takes a millisecond or more beyond the load's
/// price whatever it reads, and a chain at 8K cells no more than two for them.
/// Damped by the readings, chains alone had the term of the 27B's rounds, and
/// with it the price of a tree, further above what the trees took.
const SHALLOW: f64 = 1024.0;

/// What a cell that the rows read costs, from what steps took beyond the
/// price of their rows at load: the least squares of
/// `excess = per_cell * cells`, a line through zero, because the load measured
/// the same rows with next to no cells.
///
/// That one number can be told from any step that reads cells, also where
/// every step has the same rows at nearly the same depth (one request that
/// decodes, one long prompt read in pieces), which is where the three terms of
/// [`ContextFit`] cannot be told apart. A step counts by the square of its
/// cells, so the steps deep in a context, whose price turns on the term, set
/// it; at the start of a context, where a few milliseconds of a busy machine
/// over a few cells would be read as a dear cell, a step says little
/// ([`SHALLOW`]). It holds for a model whose steps do the same work as those of
/// the load; one whose steps wait for what they fetch takes longer for other
/// reasons.
#[derive(Clone, Debug)]
pub(crate) struct ExcessFit {
    decay: f64,
    sum_cc: f64,
    sum_cy: f64,
}

impl ExcessFit {
    /// A fit that weighs each step `decay` times the step after it.
    pub(crate) fn new(decay: f64) -> Self {
        assert!(decay > 0.0 && decay <= 1.0, "decay must be in (0, 1]");
        Self { decay, sum_cc: 0.0, sum_cy: 0.0 }
    }

    /// Records that a step that carried `load` took `ms` milliseconds more
    /// than its rows did at load (less, when negative).
    pub(crate) fn observe(&mut self, load: Load, ms: f64) {
        let c = load.cells as f64;
        let shallow = f64::from(load.rows) * SHALLOW;
        self.sum_cc = self.sum_cc * self.decay + c * c + shallow * shallow;
        self.sum_cy = self.sum_cy * self.decay + c * ms;
    }

    /// Milliseconds a cell, never negative; 0 before a step read any.
    pub(crate) fn per_cell_ms(&self) -> f64 {
        if self.sum_cc > 0.0 { (self.sum_cy / self.sum_cc).max(0.0) } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_reads_its_cells_once_or_with_every_row() {
        assert_eq!(Load::window(1000, 8, true), Load { rows: 8, cells: 1000 });
        assert_eq!(Load::window(1000, 8, false), Load { rows: 8, cells: 8000 });
        assert_eq!(Load::window(1000, 1, true), Load::window(1000, 1, false));
    }

    /// Step times measured with llama.cpp on the target machine (Qwen3.8-27B,
    /// tensor split over two GPUs, 16k tokens of context).
    const MEASURED: [(u32, f64); 8] = [
        (1, 33.5),
        (3, 36.9),
        (8, 50.6),
        (16, 57.7),
        (32, 71.9),
        (64, 104.5),
        (128, 177.8),
        (256, 325.8),
    ];

    /// `rows` rows that read nothing, for steps whose context is not known.
    fn rows(rows: u32) -> Load {
        Load { rows, cells: 0 }
    }

    /// The line over rows at `rows`.
    fn predict(model: &ContextFit, rows: u32) -> Option<f64> {
        let (base, per_row) = model.line()?;
        Some(base + per_row * f64::from(rows))
    }

    #[test]
    fn a_line_fits_measured_step_times() {
        let mut model = ContextFit::new(1.0);
        for (n, ms) in MEASURED {
            model.observe(rows(n), ms);
        }
        let (base, per_row) = model.line().unwrap();
        assert!((30.0..45.0).contains(&base), "base {base}");
        assert!((1.0..1.3).contains(&per_row), "per row {per_row}");
        for (n, ms) in MEASURED {
            let predicted = predict(&model, n).unwrap();
            assert!((predicted - ms).abs() / ms < 0.2, "{n} rows: {predicted} vs {ms}");
        }
    }

    #[test]
    fn follows_a_change_and_ignores_nonsense() {
        let mut model = ContextFit::new(0.9);
        assert_eq!(predict(&model, 4), None);
        for i in 0..200u32 {
            let n = 1 + i % 8;
            model.observe(rows(n), 10.0 + 2.0 * f64::from(n));
        }
        assert!((predict(&model, 4).unwrap() - 18.0).abs() < 0.5);
        // The context got deeper: every step is 20 ms slower.
        for i in 0..200u32 {
            let n = 1 + i % 8;
            model.observe(rows(n), 30.0 + 2.0 * f64::from(n));
            model.observe(rows(n), f64::NAN);
            model.observe(rows(n), -5.0);
        }
        assert!((predict(&model, 4).unwrap() - 38.0).abs() < 0.5);
    }

    #[test]
    fn one_step_size_gives_a_cautious_slope() {
        let mut model = ContextFit::new(0.98);
        for _ in 0..10 {
            model.observe(rows(2), 40.0);
        }
        let (base, per_row) = model.line().unwrap();
        assert_eq!(base, 0.0);
        assert!((per_row - 20.0).abs() < 1e-9, "{per_row}");
    }

    /// What a step costs in milliseconds:
    /// `base_ms + per_row_ms * rows + per_cell_ms * cells`.
    #[derive(Clone, Copy, Debug)]
    struct Cost {
        base_ms: f64,
        per_row_ms: f64,
        per_cell_ms: f64,
    }

    impl Cost {
        fn ms(&self, load: Load) -> f64 {
            self.base_ms
                + self.per_row_ms * f64::from(load.rows)
                + self.per_cell_ms * load.cells as f64
        }
    }

    /// The fit's terms as a cost.
    fn fitted(model: &ContextFit) -> Option<Cost> {
        let (base_ms, per_row_ms, per_cell_ms) = model.fit()?;
        Some(Cost { base_ms, per_row_ms, per_cell_ms })
    }

    /// A machine whose steps cost 30 ms, 1.1 ms per row and 4e-6 ms per cell
    /// read (a row at 100 000 tokens costs 0.4 ms of attention).
    const TRUE: Cost = Cost { base_ms: 30.0, per_row_ms: 1.1, per_cell_ms: 4e-6 };

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// A step like the conductor composes them: a few generating sequences at
    /// their depths and sometimes a chunk of a prompt.
    fn random_step(rng: &mut Rng) -> Load {
        let mut load = Load::default();
        for _ in 0..rng.below(6) {
            load = load.plus(Load::chunk(rng.below(120_000), 1 + rng.below(4) as u32));
        }
        if rng.below(3) == 0 {
            load = load.plus(Load::chunk(rng.below(200_000), 1 + rng.below(256) as u32));
        }
        if load.rows == 0 { Load::chunk(rng.below(1000), 1) } else { load }
    }

    #[test]
    fn the_fit_recovers_what_rows_and_context_cost() {
        let mut rng = Rng(0x5eed);
        let mut model = ContextFit::new(1.0);
        for _ in 0..400 {
            let load = random_step(&mut rng);
            // Two percent of noise, as timers and other load give.
            let noise = 1.0 + (rng.below(401) as f64 - 200.0) / 10_000.0;
            model.observe(load, TRUE.ms(load) * noise);
        }
        let cost = fitted(&model).unwrap();
        assert!((cost.base_ms - 30.0).abs() < 1.5, "{cost:?}");
        assert!((cost.per_row_ms - 1.1).abs() < 0.1, "{cost:?}");
        assert!((cost.per_cell_ms - 4e-6).abs() < 2e-7, "{cost:?}");

        // The same 64 rows of a prompt, shallow and deep. A model without the
        // context term gives both the same time and is wrong for at least one
        // of them by a fifth.
        let shallow = Load::chunk(1_000, 64);
        let deep = Load::chunk(200_000, 64);
        for load in [shallow, deep] {
            let (predicted, real) = (cost.ms(load), TRUE.ms(load));
            assert!((predicted - real).abs() / real < 0.03, "{load:?}: {predicted} vs {real}");
        }
        let line = predict(&model, 64).unwrap();
        let worst = [shallow, deep]
            .iter()
            .map(|l| (line - TRUE.ms(*l)).abs() / TRUE.ms(*l))
            .fold(0.0, f64::max);
        assert!(worst > 0.2, "the line over rows alone was off by only {worst}");
    }

    #[test]
    fn a_chunk_of_a_prompt_costs_a_quadratic_in_its_length() {
        // SGLang's form: reading l tokens from nothing costs a l^2 + b l + c,
        // so a chunk of x rows after L costs a x^2 + (2 a L + b) x. Here a is
        // per_cell / 2 and b is per_row - per_cell / 2.
        let (a, b) = (TRUE.per_cell_ms / 2.0, TRUE.per_row_ms - TRUE.per_cell_ms / 2.0);
        for (context, rows) in [(0u64, 1u32), (0, 4096), (50_000, 512), (250_000, 2048)] {
            let (l, x) = (context as f64, f64::from(rows));
            let quadratic = a * x * x + (2.0 * a * l + b) * x;
            let chunk = TRUE.ms(Load::chunk(context, rows)) - TRUE.base_ms;
            assert!(
                (chunk - quadratic).abs() < 1e-9 * quadratic.max(1.0),
                "{chunk} vs {quadratic}"
            );
        }
        // Two chunks in a row cost what one chunk of both costs.
        let whole = Load::chunk(1000, 300);
        assert_eq!(Load::chunk(1000, 100).plus(Load::chunk(1100, 200)), whole);
    }

    #[test]
    fn without_contexts_the_cost_is_the_line() {
        let mut model = ContextFit::new(1.0);
        assert_eq!(model.fit(), None);
        for (n, ms) in MEASURED {
            model.observe(rows(n), ms);
        }
        let (base, per_row) = model.line().unwrap();
        assert_eq!(model.fit(), Some((base, per_row, 0.0)));
    }

    #[test]
    fn steps_that_cannot_tell_rows_from_context_give_the_simpler_model() {
        // One sequence at one depth, windows of 1 to 8 rows: cells are the
        // rows times the depth (nearly), so the two terms cannot be told
        // apart. The line is right for such steps and nothing is negative.
        let mut model = ContextFit::new(1.0);
        for i in 0..64u32 {
            let load = Load::chunk(40_000, 1 + i % 8);
            model.observe(load, TRUE.ms(load));
        }
        let cost = fitted(&model).unwrap();
        assert_eq!(cost.per_cell_ms, 0.0, "{cost:?}");
        let seen = Load::chunk(40_000, 5);
        assert!((cost.ms(seen) - TRUE.ms(seen)).abs() < 0.05, "{cost:?}");

        // One row per step, at growing depth: rows never vary, so the base
        // cannot be told from the row. Attention is found; the rest goes on
        // the row, as in the line.
        let mut model = ContextFit::new(1.0);
        for i in 0..64u64 {
            let load = Load::chunk(i * 2_000, 1);
            model.observe(load, TRUE.ms(load));
        }
        let cost = fitted(&model).unwrap();
        assert_eq!(cost.base_ms, 0.0);
        assert!((cost.per_cell_ms - 4e-6).abs() < 1e-9, "{cost:?}");
        assert!((cost.per_row_ms - 31.1).abs() < 1e-6, "{cost:?}");

        // Noise that would fit a negative context term gives none.
        let mut model = ContextFit::new(1.0);
        let mut rng = Rng(7);
        for _ in 0..200 {
            let load = random_step(&mut rng);
            let ms = 30.0 + 1.1 * f64::from(load.rows) - 1e-7 * load.cells as f64;
            model.observe(load, ms.max(0.0));
        }
        let cost = fitted(&model).unwrap();
        assert!(cost.per_cell_ms >= 0.0 && cost.per_row_ms >= 0.0 && cost.base_ms >= 0.0);
    }

    #[test]
    fn the_context_term_follows_a_change() {
        let mut rng = Rng(99);
        let mut model = ContextFit::new(0.97);
        for _ in 0..600 {
            let load = random_step(&mut rng);
            model.observe(load, TRUE.ms(load));
        }
        assert!((fitted(&model).unwrap().per_cell_ms - 4e-6).abs() < 1e-8);
        // Another kernel takes over (pages moved to RAM, say): attention costs
        // three times as much per cell.
        let slow = Cost { per_cell_ms: 12e-6, ..TRUE };
        for _ in 0..600 {
            let load = random_step(&mut rng);
            model.observe(load, slow.ms(load));
        }
        let cost = fitted(&model).unwrap();
        assert!((cost.per_cell_ms - 12e-6).abs() < 2e-7, "{cost:?}");
        // A row at 100 000 tokens costs 2.3 ms now: 1.1 and 12e-6 per cell.
        assert!((cost.per_row_ms + cost.per_cell_ms * 100_000.0 - 2.3).abs() < 0.05, "{cost:?}");
    }
}
