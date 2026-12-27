//! How prompts and generation take turns on the devices.
//!
//! A prompt is read in steps of its own, between rounds of generation, and
//! never as rows of a round. A round that verifies drafts keeps the inputs of
//! its rows for the commit that follows, so it has room for the rows of the
//! windows and no more; and a prompt's rows are cheapest where many of them
//! share one pass over the weights, which a round next to a draft window
//! cannot give them. So the two alternate, and what is chosen is how long each
//! one runs (after TensorFold's lanes, which came to the same: the long
//! prompt's step "owes" the generating sequences the time they would have had).
//!
//! The one setting is the *floor*: the rate, in tokens per second, that every
//! sequence that generates keeps while prompts are read. What generation
//! gives up beyond it goes to the prompts. The share measures what rounds give
//! a generating sequence (`r` tokens per millisecond of rounds, the mean of
//! the sequences over the last rounds), and a step for prompts that takes `t`
//! milliseconds leaves owed the rounds that bring the rate of the sequences
//! over both back to the floor `f`:
//!
//! ```text
//! rounds = (f * t - riding) / (r - f)
//! ```
//!
//! where `riding` is the token each sequence got in the step itself (see
//! below). A round pays back what it takes. So the split follows what the
//! devices do: a model, a context or a text whose rounds give more tokens
//! keeps its floor in less time and leaves the prompts more of it. Two bounds
//! hold it: the rounds owed are never fewer than none (a prompt never waits for
//! rounds a sequence does not need) and never more than the step's own time
//! (generation gets at most half of the time while prompts wait, which is
//! what a floor the rounds cannot reach leaves: a slow model, many sequences;
//! and what is owed while no round has been measured yet).
//!
//! The generating sequences do not stand still while a prompt is read: each
//! rides along in the prompt's step with the row of its newest token (no
//! drafts), so they get a token per step for the rows they cost.
//!
//! Two rules keep the first token of a short prompt close to what the devices
//! need for it:
//!
//! - A step for prompts takes at most one *piece* of rows, where the model's
//!   prompt kernels reach their rate (a smaller piece pays the pass over the
//!   weights again and reads the prompt slower; a larger one stops the
//!   generating sequences for longer). A prompt with no more rows left than
//!   a piece runs whole.
//! - A prompt that a piece completes does not wait for the debt of a long
//!   prompt to be paid, as long as the debt is no more than one whole piece
//!   leaves. Its own debt is added, so over time the share holds, and a burst
//!   of short prompts is read in one step (half of its rows at least go to the
//!   shortest, [`plan`](crate::plan())) and then pays once.
//!
//! Priorities (see [`Admission`](crate::Admission)), which a [`Standing`]
//! tells: a prompt that has started and outranks every sequence that
//! generates owes them nothing and is read in pieces at once, the generating
//! sequences riding along; the planner gives it the rows of the piece first.
//! A prompt of the same priority takes turns with them as above, at the
//! floor. A prompt of a worse priority than a sequence that generates takes
//! less: the sequence is owed [`BEHIND_OWED`] times the prompt's time in
//! rounds, two thirds of the time while the prompt is read, so that it keeps
//! its pace above the floor (the floor still holds when it asks for more).
//!
//! A prompt that is read alone (nobody generates, no other prompt waits)
//! takes the widest step there is, which may borrow memory for its time (the
//! expert slots of a mixture of experts lend it VRAM). Once another request
//! waits, the steps of prompt shrink to a piece, which the caller bounds in
//! time ([`Pending::piece_rows`]): the request that waits gets its step after
//! the one in flight and one piece at most. While nobody generates, a prompt
//! that a piece holds whole makes that piece as small as it needs, where a
//! smaller piece costs little more a row ([`Pending::piece_multiple`]): its first
//! token does not wait for a long prompt's rows beside its own.

/// What the next step is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// Generation: the sequences that generate verify their drafts. No prompt
    /// rows.
    Round,
    /// Prompts: up to `rows` rows of started prompts in a step of their own,
    /// with the newest token of every generating sequence riding along (the
    /// step has `rows` rows of prompt and a row for each of those).
    Piece { rows: u32 },
}

/// What waits for the next step.
#[derive(Clone, Copy, Debug)]
pub struct Pending<'a> {
    /// The sequences that generate.
    pub generating: u32,
    /// The rows still to read of each prompt that has started.
    pub prompts: &'a [u32],
    /// Those of them that can run now.
    pub ready: &'a [Ready],
    /// The rows of a piece of prompt, the newest tokens of the generating
    /// sequences included: what a step for prompts takes while another
    /// request waits.
    pub piece_rows: u32,
    /// The rows a smaller piece is a whole number of, for a model whose smaller pieces cost
    /// little more a row (a dense one); 0 where a smaller piece is a slower one. From two of
    /// them on a piece costs about the same a row whatever their number. One alone costs more:
    /// under a split, where it is one group and nothing overlaps, about 1.5 times as much. It is
    /// taken all the same for a short prompt beside a long one: it ends sooner than two.
    pub piece_multiple: u32,
    /// The most rows of a step: what a prompt read alone takes.
    pub max_rows: u32,
    /// How the prompts that have started stand to the sequences that generate.
    pub standing: Standing,
}

/// A prompt that has started and has rows that can run now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ready {
    /// A lower number goes first ([`Request::priority`](crate::Request::priority)).
    pub priority: i32,
    /// The rows that can run now: those before the first image that is not computed yet.
    pub rows: u32,
    /// Whether these are all the rows it has left.
    pub whole: bool,
}

/// The priority of the prompts that have started, against that of the
/// sequences that generate (a lower number is better): the best of each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Standing {
    /// A prompt that has started has a better priority than every sequence
    /// that generates: it is not held back by what is owed to them.
    Ahead,
    /// The best of the two is of the same priority (and so is every request
    /// of a server whose requests name none): the prompts take turns with
    /// generation at its floor.
    #[default]
    Level,
    /// A sequence that generates has a better priority than every prompt that
    /// has started: the prompts take less, so that it keeps its pace above
    /// the floor.
    Behind,
}

/// The rounds, in milliseconds, that a step for prompts of a worse priority
/// owes for every millisecond it takes: generation of a better priority gets
/// two thirds of the time while such a prompt is read, and so about two thirds
/// of its pace (measured on the 27B, a prompt of 8.8k rows beside one
/// sequence: the floor of 20 tokens a second left it 0.38 of its pace and the
/// prompt 12 s; 1 left it 0.48 and 15 s; 2, 0.63 and 22 s; 4, 0.7 and 33 s: a
/// worse prompt costs the better generation less than a third, and beyond
/// two the pace gains little for the time the prompt loses).
pub const BEHIND_OWED: f64 = 2.0;

/// How many rounds of the last ones the measured rate of rounds stands for,
/// about: each round weighs this much less than the one after it.
const RATE_KEEPS: f64 = 0.95;

/// The debt of the prompts to the generating sequences.
#[derive(Clone, Debug)]
pub struct Share {
    /// Tokens per millisecond that every generating sequence keeps while
    /// prompts are read.
    floor: f64,
    /// What the last rounds gave a generating sequence, tokens and
    /// milliseconds, each round weighing [`RATE_KEEPS`] of the one after it.
    tokens: f64,
    ms: f64,
    owed_ms: f64,
}

impl Share {
    /// For a floor of `floor` tokens per second (0: generation keeps only the
    /// token each sequence gets in a step of prompt).
    pub fn new(floor: f64) -> Self {
        assert!(floor >= 0.0 && floor.is_finite(), "a floor of 0 or more, got {floor}");
        Self { floor: floor / 1e3, tokens: 0.0, ms: 0.0, owed_ms: 0.0 }
    }

    /// Milliseconds of rounds that are owed now.
    pub fn owed_ms(&self) -> f64 {
        self.owed_ms
    }

    /// What the last rounds gave a generating sequence, in tokens per
    /// millisecond; `None` before the first round.
    pub fn rate(&self) -> Option<f64> {
        (self.ms > 0.0).then(|| self.tokens / self.ms)
    }

    /// The milliseconds of rounds that work for prompts of `ms` milliseconds
    /// leaves owed, in which each generating sequence got `riding` tokens:
    /// what brings their rate over both back to the floor, and at most `ms`
    /// (half of the time). For prompts of a worse priority than a generating
    /// sequence ([`Standing::Behind`]) at least [`BEHIND_OWED`] times `ms`.
    pub fn rounds_for(&self, ms: f64, riding: f64, standing: Standing) -> f64 {
        let owed = self.rounds_to_floor(ms, riding);
        if standing == Standing::Behind { owed.max(ms * BEHIND_OWED) } else { owed }
    }

    /// What brings the rate over both back to the floor, at most `ms`.
    fn rounds_to_floor(&self, ms: f64, riding: f64) -> f64 {
        let need = self.floor * ms - riding;
        if need <= 0.0 {
            return 0.0;
        }
        match self.rate() {
            Some(rate) if rate > self.floor => (need / (rate - self.floor)).min(ms),
            _ => ms,
        }
    }

    /// The rows of a step for several prompts while nobody generates, with a piece of `piece`
    /// rows: twice what the prompts have left that such a piece holds together, the shortest
    /// first, in whole [`Pending::piece_multiple`]s. The planner gives half of a step to the
    /// prompt whose turn it is ([`plan`](crate::plan())), so those still complete in it, and do
    /// not wait for the rows of a long prompt that would fill the piece. Only prompts of the best
    /// priority that can run now count: the planner gives them their rows first, so a short one
    /// of a worse priority may get none, and a small step would only slow the others. One that
    /// cannot end in the step (an image of it is not computed yet) takes its rows of it, but
    /// does not make it small.
    fn shared_piece(pending: &Pending<'_>, piece: u32) -> u32 {
        let multiple = pending.piece_multiple;
        if multiple == 0 {
            return piece;
        }
        let can_run = || pending.ready.iter().filter(|p| p.rows > 0);
        let best = can_run().map(|p| p.priority).min();
        let mut first: Vec<&Ready> = can_run().filter(|p| Some(p.priority) == best).collect();
        // Of two with the same rows the one cut at an image counts first, so that a step made for
        // the whole one has room for both.
        first.sort_unstable_by_key(|p| (p.rows, p.whole));
        // The rows up to the last prompt that ends within a piece.
        let (mut sum, mut short) = (0u32, 0);
        for prompt in first {
            sum = sum.saturating_add(prompt.rows);
            if sum > piece {
                break;
            }
            if prompt.whole {
                short = sum;
            }
        }
        match short {
            0 => piece,
            rows => rows.saturating_mul(2).div_ceil(multiple).saturating_mul(multiple).min(piece),
        }
    }

    /// What the next step is. `price` is the time of a step of that many rows
    /// in milliseconds.
    pub fn next(&self, pending: &Pending<'_>, price: impl Fn(u32) -> f64) -> Turn {
        let piece = pending.piece_rows.clamp(1, pending.max_rows.max(1));
        // The rows of prompt that fit with the rows of the sequences that
        // ride along: a step of one row more than a piece runs its last row
        // as a step of its own.
        let rows = piece.saturating_sub(pending.generating).max(1);
        let started = pending.prompts.iter().filter(|&&left| left > 0).count();
        if started == 0 {
            return Turn::Round;
        }
        if pending.generating == 0 {
            // Alone, the widest step; next to another prompt, a piece, which
            // the planner shares between them.
            let rows = match started {
                1 => pending.max_rows,
                _ => Self::shared_piece(pending, piece),
            };
            return Turn::Piece { rows };
        }
        if self.owed_ms <= 0.0 || pending.standing == Standing::Ahead {
            return Turn::Piece { rows };
        }
        let completes = pending.prompts.iter().any(|&left| left > 0 && left <= rows);
        // What one whole piece leaves owed: a short prompt may go ahead of
        // that, and of no more.
        if completes && self.owed_ms <= self.rounds_for(price(piece), 1.0, pending.standing) {
            return Turn::Piece { rows };
        }
        Turn::Round
    }

    /// Books work for prompts that took `ms` milliseconds (a step for
    /// prompts, or the image tower's units for one), while `generating`
    /// sequences generated, each of which got `riding` tokens meanwhile (the
    /// newest token that rides along in a piece): nobody to pay means no debt.
    /// `crowded` says that a request waits in line for a place: the generating
    /// sequences, which give places back, then get half of the time at least,
    /// whatever the floor, as a prompt's own request does not end before its reply.
    /// `standing` is that of the prompts against the sequences.
    pub fn prompts_ran(
        &mut self,
        ms: f64,
        riding: f64,
        generating: u32,
        crowded: bool,
        standing: Standing,
    ) {
        if generating == 0 {
            self.owed_ms = 0.0;
            return;
        }
        let owed = self.rounds_for(ms, riding, standing);
        self.owed_ms += if crowded { owed.max(ms) } else { owed };
    }

    /// Books a round that took `ms` milliseconds (its drafts' step included)
    /// and gave each of the `generating` sequences `tokens` tokens, as the
    /// mean over them. `waiting` says whether a prompt was waiting for its
    /// turn: rounds that nobody waited for are no credit. Every round teaches
    /// the rate of rounds, whoever waited.
    pub fn round_ran(&mut self, ms: f64, tokens: f64, generating: u32, waiting: bool) {
        if generating > 0 && ms > 0.0 && tokens.is_finite() {
            self.tokens = self.tokens * RATE_KEEPS + tokens;
            self.ms = self.ms * RATE_KEEPS + ms;
        }
        if generating == 0 || !waiting {
            self.owed_ms = 0.0;
            return;
        }
        // A round that overshoots leaves a credit of up to its own time
        // (rounds are only run while something is owed), which the next debt
        // starts from: rounds come in lumps, and the share holds over time
        // whatever the size of the lump.
        self.owed_ms -= ms;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step of a model whose weights take 33 ms to read and every row 1.1.
    fn price(rows: u32) -> f64 {
        33.0 + 1.1 * f64::from(rows)
    }

    fn pending(generating: u32, prompts: &[u32]) -> Pending<'_> {
        Pending {
            generating,
            prompts,
            ready: &[],
            piece_rows: 256,
            piece_multiple: 0,
            max_rows: 512,
            standing: Standing::Level,
        }
    }

    /// A share whose rounds have given a generating sequence 2.31 tokens in
    /// 33 ms: 0.07 tokens per millisecond.
    fn measured(floor: f64) -> Share {
        let mut share = Share::new(floor);
        for _ in 0..200 {
            share.round_ran(33.0, 2.31, 1, false);
        }
        share
    }

    /// Plays one generating sequence and prompts against each other until the
    /// prompts are read, a round taking 33 ms and giving `tokens` tokens.
    /// Returns the milliseconds the prompts took, the tokens the sequence got
    /// meanwhile, and the pieces.
    fn play(share: &mut Share, prompts: &mut [u32], tokens: f64) -> (f64, f64, u32) {
        let (mut time, mut got, mut pieces) = (0.0, 0.0, 0);
        while prompts.iter().any(|&p| p > 0) {
            match share.next(&pending(1, prompts), price) {
                Turn::Round => {
                    share.round_ran(33.0, tokens, 1, true);
                    time += 33.0;
                    got += tokens;
                }
                Turn::Piece { rows } => {
                    let mut left = rows;
                    for p in prompts.iter_mut() {
                        let take = (*p).min(left);
                        *p -= take;
                        left -= take;
                    }
                    let ms = price(rows - left + 1);
                    share.prompts_ran(ms, 1.0, 1, false, Standing::Level);
                    time += ms;
                    got += 1.0;
                    pieces += 1;
                }
            }
        }
        (time, got, pieces)
    }

    #[test]
    fn nobody_generating_gives_a_prompt_the_widest_step() {
        let share = Share::new(20.0);
        assert_eq!(share.next(&pending(0, &[2000]), price), Turn::Piece { rows: 512 });
        assert_eq!(share.next(&pending(0, &[2000, 0]), price), Turn::Piece { rows: 512 });
        assert_eq!(share.next(&pending(0, &[]), price), Turn::Round);
        assert_eq!(share.next(&pending(3, &[0]), price), Turn::Round);
    }

    #[test]
    fn a_prompt_that_waits_next_to_a_long_one_makes_the_steps_pieces() {
        let share = Share::new(20.0);
        assert_eq!(share.next(&pending(0, &[20_000, 40]), price), Turn::Piece { rows: 256 });
    }

    /// The rows of the next step while nobody generates, with pieces of 896 rows.
    fn shared_rows(share: &Share, piece_multiple: u32, prompts: &[u32], ready: &[Ready]) -> u32 {
        let pending = Pending {
            ready,
            piece_rows: 896,
            max_rows: 1024,
            piece_multiple,
            ..pending(0, prompts)
        };
        match share.next(&pending, price) {
            Turn::Piece { rows } => rows,
            Turn::Round => panic!("nobody generates"),
        }
    }

    #[test]
    fn a_short_prompt_makes_the_piece_it_shares_as_small_as_it_needs() {
        let share = Share::new(20.0);
        let rows = |piece_multiple, prompts: &[u32]| {
            let ready = |&rows: &u32| Ready { priority: 0, rows, whole: true };
            let ready: Vec<Ready> = prompts.iter().map(ready).collect();
            shared_rows(&share, piece_multiple, prompts, &ready)
        };
        // Half of the step is the long prompt's when its turn has come.
        assert_eq!(rows(128, &[20_000, 40]), 128);
        assert_eq!(rows(256, &[40, 20_000]), 256);
        assert_eq!(rows(128, &[20_000, 300]), 640);
        // Several short ones go together, and those that do not fit wait as before.
        assert_eq!(rows(128, &[100, 20_000, 40]), 384);
        assert_eq!(rows(128, &[800, 20_000, 40]), 896);
        assert_eq!(rows(128, &[100, 100, 100, 100]), 896);
        // Never more than a piece; nothing short, or a model whose smaller pieces are slower.
        assert_eq!(rows(128, &[20_000, 700]), 896);
        assert_eq!(rows(128, &[20_000, 9_000]), 896);
        assert_eq!(rows(0, &[20_000, 40]), 896);
        // Read alone, and beside a sequence that generates.
        assert_eq!(rows(128, &[40]), 1024);
        let short = [Ready { priority: 0, rows: 40, whole: true }];
        let beside = Pending { piece_multiple: 128, ready: &short, ..pending(1, &[20_000, 40]) };
        assert_eq!(share.next(&beside, price), Turn::Piece { rows: 255 });
    }

    /// The planner gives the rows of a step to the best priority first, so a short prompt of a
    /// worse one gets none of a small step.
    #[test]
    fn only_a_short_prompt_that_gets_its_rows_makes_the_piece_small() {
        let share = Share::new(20.0);
        // Priority, rows left, and those of them that can run now.
        let rows = |prompts: &[(i32, u32, u32)]| {
            let left: Vec<u32> = prompts.iter().map(|p| p.1).collect();
            let ready: Vec<Ready> = prompts
                .iter()
                .map(|&(priority, left, rows)| Ready { priority, rows, whole: rows == left })
                .collect();
            shared_rows(&share, 128, &left, &ready)
        };
        assert_eq!(rows(&[(-1, 20_000, 20_000), (0, 40, 40)]), 896, "it waits for the long one");
        assert_eq!(rows(&[(0, 20_000, 20_000), (-1, 40, 40)]), 128, "it goes first");
        assert_eq!(rows(&[(0, 20_000, 20_000), (0, 300, 300), (1, 40, 40)]), 640);
        assert_eq!(rows(&[(-1, 9_000, 9_000), (-1, 40, 40), (0, 300, 300)]), 128);
        // An image that is not computed yet: the prompt cannot run, or not to its end.
        assert_eq!(rows(&[(0, 20_000, 20_000), (0, 40, 0)]), 896);
        assert_eq!(rows(&[(0, 20_000, 20_000), (0, 40, 10)]), 896);
        assert_eq!(rows(&[(0, 20_000, 20_000), (-1, 40, 0), (0, 40, 40)]), 128);
        // Its rows that can run are read before the longer prompt's, and take room.
        assert_eq!(rows(&[(0, 20_000, 20_000), (0, 40, 10), (0, 60, 60)]), 256);
        // So are they before those of a whole prompt of the same rows, whatever the order.
        assert_eq!(rows(&[(0, 20_000, 20_000), (0, 40, 40), (0, 90, 40)]), 256);
        assert_eq!(rows(&[(0, 20_000, 20_000), (0, 90, 40), (0, 40, 40)]), 256);
    }

    #[test]
    fn a_prompt_goes_first_when_nothing_is_owed_and_a_long_one_in_pieces() {
        let share = Share::new(20.0);
        // The two sequences that generate ride along: 254 rows of prompt.
        assert_eq!(share.next(&pending(2, &[40]), price), Turn::Piece { rows: 254 });
        assert_eq!(share.next(&pending(2, &[5000]), price), Turn::Piece { rows: 254 });
    }

    #[test]
    fn a_piece_leaves_owed_the_rounds_that_bring_generation_back_to_its_floor() {
        // 0.07 tokens a millisecond in rounds against a floor of 0.02: a piece
        // of 300 ms in which the sequence got its newest token needs 5 tokens
        // more, which rounds bring in 100 ms beyond the floor's own share.
        let mut share = measured(20.0);
        assert!((share.rate().unwrap() - 0.07).abs() < 1e-9);
        share.prompts_ran(300.0, 1.0, 1, false, Standing::Level);
        assert!((share.owed_ms() - 100.0).abs() < 1e-6, "{}", share.owed_ms());
        let long = pending(1, &[5000]);
        assert_eq!(share.next(&long, price), Turn::Round);
        share.round_ran(60.0, 4.2, 1, true);
        assert_eq!(share.next(&long, price), Turn::Round);
        share.round_ran(50.0, 3.5, 1, true);
        assert!((share.owed_ms() + 10.0).abs() < 1e-6, "the round that overshot is a credit");
        assert_eq!(share.next(&long, price), Turn::Piece { rows: 255 });

        // A higher floor owes more; a floor the rounds cannot reach, half.
        let mut thirty = measured(30.0);
        thirty.prompts_ran(300.0, 1.0, 1, false, Standing::Level);
        assert!((thirty.owed_ms() - 200.0).abs() < 1e-6, "{}", thirty.owed_ms());
        let mut unreachable = measured(80.0);
        unreachable.prompts_ran(300.0, 1.0, 1, false, Standing::Level);
        assert_eq!(unreachable.owed_ms(), 300.0);
        // So does a piece before any round was measured.
        let mut fresh = Share::new(20.0);
        fresh.prompts_ran(300.0, 1.0, 1, false, Standing::Level);
        assert_eq!(fresh.owed_ms(), 300.0);
    }

    #[test]
    fn a_request_waiting_for_a_place_gives_generation_half_whatever_the_floor() {
        // The generating sequences give places back: while a request waits for
        // one, a piece leaves its own time owed, at a floor of 20 as of none.
        for floor in [0.0, 20.0] {
            let mut share = measured(floor);
            share.prompts_ran(300.0, 1.0, 1, true, Standing::Level);
            assert_eq!(share.owed_ms(), 300.0, "floor {floor}");
        }
    }

    #[test]
    fn a_floor_of_nothing_or_one_the_riding_tokens_keep_owes_nothing() {
        let mut none = measured(0.0);
        none.prompts_ran(300.0, 1.0, 2, false, Standing::Level);
        assert_eq!(none.owed_ms(), 0.0);
        assert_eq!(none.next(&pending(1, &[5000]), price), Turn::Piece { rows: 255 });
        // One token in a piece of 100 ms is 10 tokens a second.
        let mut low = measured(10.0);
        low.prompts_ran(100.0, 1.0, 1, false, Standing::Level);
        assert_eq!(low.owed_ms(), 0.0);
    }

    #[test]
    fn a_short_prompt_goes_ahead_of_the_debt_of_one_piece_and_no_more() {
        let mut share = measured(20.0);
        let piece = Turn::Piece { rows: 254 };
        // One whole piece's debt.
        share.prompts_ran(price(256), 1.0, 2, false, Standing::Level);
        let both = pending(2, &[5000, 60]);
        assert_eq!(share.next(&both, price), piece, "the short prompt jumps the line");
        // Its own debt is added: the next short prompt waits.
        share.prompts_ran(price(60), 1.0, 2, false, Standing::Level);
        assert_eq!(share.next(&pending(2, &[5000, 60]), price), Turn::Round);
        // And a long prompt alone always waits for the debt.
        let mut share = measured(20.0);
        share.prompts_ran(price(256), 1.0, 2, false, Standing::Level);
        assert_eq!(share.next(&pending(2, &[5000]), price), Turn::Round);
    }

    #[test]
    fn a_prompt_that_outranks_every_generating_sequence_does_not_wait_for_the_debt() {
        let mut share = Share::new(20.0);
        share.prompts_ran(900.0, 1.0, 2, false, Standing::Level);
        let long = pending(2, &[5000]);
        assert_eq!(share.next(&long, price), Turn::Round);
        let ahead = Pending { standing: Standing::Ahead, ..long };
        assert_eq!(share.next(&ahead, price), Turn::Piece { rows: 254 });
        // Its pieces are owed all the same, to the prompts that come after it.
        share.prompts_ran(300.0, 1.0, 2, false, Standing::Level);
        assert_eq!(share.owed_ms(), 1200.0);
    }

    #[test]
    fn a_prompt_of_a_worse_priority_owes_generation_twice_its_time_at_least() {
        // 0.07 tokens a millisecond in rounds against a floor of 0.02: a piece
        // of 300 ms owes 100 ms at the floor, 600 ms behind a better sequence.
        let mut level = measured(20.0);
        level.prompts_ran(300.0, 1.0, 1, false, Standing::Level);
        assert!((level.owed_ms() - 100.0).abs() < 1e-6, "{}", level.owed_ms());
        let mut behind = measured(20.0);
        behind.prompts_ran(300.0, 1.0, 1, false, Standing::Behind);
        assert!((behind.owed_ms() - 300.0 * BEHIND_OWED).abs() < 1e-6, "{}", behind.owed_ms());
        // A floor that asks for more than that still holds.
        let mut high = measured(80.0);
        high.prompts_ran(300.0, 1.0, 1, false, Standing::Behind);
        assert!(high.owed_ms() >= 600.0, "{}", high.owed_ms());
        // Nobody generating means nobody is owed, whoever outranks whom.
        let mut alone = measured(20.0);
        alone.prompts_ran(300.0, 0.0, 0, false, Standing::Behind);
        assert_eq!(alone.owed_ms(), 0.0);
        // A floor of nothing keeps nothing for a prompt of the same priority,
        // and still something for a better sequence.
        let mut none = measured(0.0);
        none.prompts_ran(300.0, 1.0, 1, false, Standing::Level);
        assert_eq!(none.owed_ms(), 0.0);
        none.prompts_ran(300.0, 1.0, 1, false, Standing::Behind);
        assert!(none.owed_ms() > 0.0);
        // A request in line for a place asks for half of the time at least,
        // and a better sequence for the more it owes.
        let mut crowded = measured(20.0);
        crowded.prompts_ran(300.0, 1.0, 1, true, Standing::Level);
        assert_eq!(crowded.owed_ms(), 300.0);
        let mut both = measured(20.0);
        both.prompts_ran(300.0, 1.0, 1, true, Standing::Behind);
        assert_eq!(both.owed_ms(), 600.0);
    }

    #[test]
    fn a_long_prompt_of_a_worse_priority_leaves_the_better_generation_more_than_the_floor() {
        // Rounds of 33 ms that give 2.31 tokens: 70 tokens a second alone; the
        // floor of 20 leaves 20 beside a prompt of the same priority.
        let rate = |standing| {
            let mut share = measured(20.0);
            let mut prompts = [8192u32];
            let (mut time, mut got) = (0.0, 0.0);
            while prompts[0] > 0 {
                let pending = Pending { standing, ..pending(1, &prompts) };
                match share.next(&pending, price) {
                    Turn::Round => {
                        share.round_ran(33.0, 2.31, 1, true);
                        time += 33.0;
                        got += 2.31;
                    }
                    Turn::Piece { rows } => {
                        prompts[0] -= rows.min(prompts[0]);
                        let ms = price(rows + 1);
                        share.prompts_ran(ms, 1.0, 1, false, standing);
                        time += ms;
                        got += 1.0;
                    }
                }
            }
            (got / time * 1e3, time)
        };
        let (level, level_time) = rate(Standing::Level);
        let (behind, behind_time) = rate(Standing::Behind);
        assert!((level - 20.0).abs() < 1.0, "{level:.1}");
        // Two thirds of the time in rounds of 70 tokens a second: 47, and the
        // rows that ride along.
        assert!(behind > 46.0, "{behind:.1}");
        assert!(behind_time > level_time, "the prompt takes longer: {behind_time} {level_time}");
    }

    #[test]
    fn a_short_prompt_of_a_worse_priority_goes_ahead_of_the_debt_of_one_piece_and_no_more() {
        // The debt of one whole piece behind a better sequence is twice its time.
        let mut share = measured(20.0);
        share.prompts_ran(price(256), 1.0, 2, false, Standing::Behind);
        let behind = |prompts| Pending { standing: Standing::Behind, ..pending(2, prompts) };
        assert_eq!(share.next(&behind(&[5000, 60]), price), Turn::Piece { rows: 254 });
        share.prompts_ran(price(60), 1.0, 2, false, Standing::Behind);
        assert_eq!(share.next(&behind(&[5000, 60]), price), Turn::Round);
        // A long prompt alone always waits for the debt.
        let mut share = measured(20.0);
        share.prompts_ran(price(256), 1.0, 2, false, Standing::Behind);
        assert_eq!(share.next(&behind(&[5000]), price), Turn::Round);
    }

    #[test]
    fn rounds_that_no_prompt_waited_for_are_no_credit() {
        let mut share = measured(20.0);
        for _ in 0..100 {
            share.round_ran(35.0, 2.0, 2, false);
        }
        assert_eq!(share.owed_ms(), 0.0);
        // A prompt that comes then is not read ahead of the debt it makes.
        share.prompts_ran(300.0, 1.0, 2, false, Standing::Level);
        assert_eq!(share.next(&pending(2, &[5000]), price), Turn::Round);
    }

    #[test]
    fn nobody_generating_means_nobody_is_owed() {
        let mut share = Share::new(20.0);
        share.prompts_ran(300.0, 1.0, 2, false, Standing::Level);
        share.prompts_ran(600.0, 0.0, 0, false, Standing::Level);
        assert_eq!(share.owed_ms(), 0.0);
        share.prompts_ran(300.0, 1.0, 2, false, Standing::Level);
        share.round_ran(30.0, 2.0, 0, true);
        assert_eq!(share.owed_ms(), 0.0);
    }

    #[test]
    fn a_long_prompt_next_to_generation_leaves_it_its_floor() {
        // Rounds of 33 ms that give 2.31 tokens: 70 tokens a second alone.
        for (floor, expected) in [(20.0, 20.0), (30.0, 30.0), (50.0, 36.0), (80.0, 36.0)] {
            let mut share = measured(floor);
            let mut prompts = [8192u32];
            let (time, got, pieces) = play(&mut share, &mut prompts, 2.31);
            let rate = got / time * 1e3;
            // Pieces of 255 rows (one is the newest token of the sequence that
            // generates); the last rounds may be missing at the end. A floor
            // above 35 tokens a second (half of 70) leaves generation half of the time.
            assert_eq!(pieces, 33);
            assert!(
                (rate - expected).abs() < expected * 0.05,
                "floor {floor}: the sequence got {rate:.1} tokens a second, not {expected}"
            );
        }
    }

    #[test]
    fn a_short_prompt_next_to_a_long_one_is_read_within_one_piece_of_waiting() {
        // A 6000-row prompt is being read; a 50-row prompt arrives after
        // three pieces, with the generating sequence owed one piece's rounds.
        let mut share = measured(20.0);
        let mut prompts = [6000u32 - 3 * 256, 50];
        share.prompts_ran(price(256), 1.0, 1, false, Standing::Level);
        let mut waited = 0.0;
        loop {
            match share.next(&pending(1, &prompts), price) {
                Turn::Round => {
                    share.round_ran(35.0, 2.0, 1, true);
                    waited += 35.0;
                }
                Turn::Piece { rows } => {
                    // A short prompt has its rows in the next piece, whatever the long one has left.
                    let take = prompts[1].min(rows);
                    prompts[1] -= take;
                    waited += price(take);
                    break;
                }
            }
        }
        assert_eq!(prompts[1], 0, "the short prompt was read whole");
        assert!(waited < 100.0, "it waited {waited} ms");
    }
}
