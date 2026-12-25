//! Composing a step.

/// Identifies a sequence to the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SeqId(pub u32);

/// What a sequence wants from the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// It has `tokens` prompt tokens that are not computed yet.
    Prefill { tokens: u32 },
    /// It is generating: it needs one row for its newest token and would like
    /// `drafts` more rows to verify proposed tokens in the same step.
    Window { drafts: u32 },
}

/// One sequence's request for the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub seq: SeqId,
    pub want: Want,
    /// How many steps in a row this sequence got nothing, for one that generates.
    pub waited_steps: u32,
    /// For a prompt: its turn, a smaller one before a larger. The prompt rows the engine had read
    /// when the prompt came, and the prompt's own rows: it does not change while the prompt waits
    /// or is read, so its turn comes after about as many rows of later prompts as it has ([`plan`]).
    pub turn: u64,
    /// Who goes first, a lower number before a higher one: every order below
    /// is by priority first.
    pub priority: i32,
}

/// The bounds a step is planned within.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The most rows a step can hold (the size of the step's scratch memory).
    pub max_rows: u32,
    /// The most rows of a step that holds the rows of more than one
    /// sequence. A model whose step wider than its own memory borrows memory
    /// for its time (Flash-Next's expert slots lend VRAM, and a prompt is
    /// read layer by layer there) runs such a step for one prompt alone; the
    /// model's own rows ([`Limits::max_rows`] for any other model).
    pub shared_rows: u32,
    /// The most prompt rows in a step that also carries generating
    /// sequences: a piece of prompt (see [`Share`](crate::Share)).
    pub prefill_rows_with_windows: u32,
}

/// What part of a step is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    /// Prompt rows. `completes` is set when these are the last rows of the
    /// prompt, so the step must produce the logits of the last row.
    Prefill { completes: bool },
    /// The newest token and `rows - 1` drafts of a generating sequence. Every
    /// row's logits are needed.
    Window,
}

/// The rows one sequence gets in a step. They are consecutive positions of
/// that sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub seq: SeqId,
    pub rows: u32,
    pub kind: PartKind,
}

/// A step: its parts in row order (generating sequences, then prompts). Sequences that asked and
/// are not in the plan wait for the next step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub parts: Vec<Part>,
}

impl Plan {
    pub fn rows(&self) -> u32 {
        self.parts.iter().map(|p| p.rows).sum()
    }
}

/// Plans the next step.
///
/// Rows are granted in this order, and within each by priority first (a
/// lower number first; see [`Request::priority`]):
///
/// 1. The newest token of every generating sequence: a person is reading
///    their output, and a row of theirs is cheap.
/// 2. Drafts, to the generating sequences that asked, in the same order as 1.
/// 3. Prompts, capped while anyone is generating. Half of their rows go to the
///    prompt whose turn it is ([`Request::turn`]), the rest to the prompts
///    with the fewest rows left, that one among them. What one half does not
///    need the other takes.
///
/// So of two prompts that come together the shorter goes first, and a prompt
/// whose turn has come goes on in every step: it takes at most about twice as
/// long as alone from there, however many shorter ones come. And a short one
/// that comes meanwhile gets its rows in the next step, however long the
/// prompts are that wait or are being read. A prompt read alone, or one that
/// has the turn and the fewest rows left, takes the whole step. The forks of a
/// decision are prompts too (short ones, which go early).
///
/// Steps that hold one prompt alone follow the same rule from step to step
/// ([`next_alone`]).
///
/// The parts of the plan are in row order, which differs from the order of
/// the grants because the drafts of a sequence follow its newest token:
/// generating sequences (with their drafts), then prompts.
///
/// A step wider than [`Limits::shared_rows`] holds one sequence's rows: when
/// the grants above give more than one sequence rows beyond it, the step is
/// planned again within it.
pub fn plan(requests: &[Request], limits: &Limits) -> Plan {
    let plan = plan_within(requests, limits, limits.max_rows);
    if plan.parts.len() > 1 && plan.rows() > limits.shared_rows {
        return plan_within(requests, limits, limits.shared_rows.min(limits.max_rows));
    }
    plan
}

/// [`plan`] for a step of at most `max_rows` rows.
fn plan_within(requests: &[Request], limits: &Limits, max_rows: u32) -> Plan {
    let mut parts = Vec::new();
    let mut left = max_rows;

    // Generating sequences, longest wait first; the order is stable so equal
    // waits keep the caller's order.
    let mut windows: Vec<(usize, &Request, u32)> = requests
        .iter()
        .filter_map(|r| match r.want {
            Want::Window { drafts } => Some((r, drafts)),
            Want::Prefill { .. } => None,
        })
        .enumerate()
        .map(|(i, (r, drafts))| (i, r, drafts))
        .collect();
    windows.sort_by_key(|(i, r, _)| (r.priority, std::cmp::Reverse(r.waited_steps), *i));

    let first_window = parts.len();
    for (_, request, _) in &windows {
        if left == 0 {
            break;
        }
        parts.push(Part { seq: request.seq, rows: 1, kind: PartKind::Window });
        left -= 1;
    }
    let after_windows = parts.len();

    for (part, (_, _, drafts)) in parts[first_window..after_windows].iter_mut().zip(&windows) {
        let extra = (*drafts).min(left);
        part.rows += extra;
        left -= extra;
    }
    let has_generation = !parts.is_empty();

    // Prompts.
    let mut budget = if has_generation { left.min(limits.prefill_rows_with_windows) } else { left };
    let mut prompts: Vec<(&Request, u32)> = requests
        .iter()
        .filter_map(|r| match r.want {
            Want::Prefill { tokens } if tokens > 0 => Some((r, tokens)),
            _ => None,
        })
        .collect();
    // Whose turn it is, for half of the rows; then the fewest rows left.
    let turn = prompts.iter().min_by_key(|(r, _)| by_turn(r)).map(|(r, _)| r.seq);
    let half = budget.div_ceil(2);
    let kept = |r: &Request, tokens: u32| if Some(r.seq) == turn { tokens.min(half) } else { 0 };
    budget -= prompts.iter().map(|&(r, tokens)| kept(r, tokens)).sum::<u32>();
    prompts.sort_by_key(|&(r, tokens)| by_rows_left(r, tokens));
    for (request, tokens) in prompts {
        let kept = kept(request, tokens);
        let more = (tokens - kept).min(budget);
        budget -= more;
        let rows = kept + more;
        if rows > 0 {
            let kind = PartKind::Prefill { completes: rows == tokens };
            parts.push(Part { seq: request.seq, rows, kind });
        }
    }
    Plan { parts }
}

/// The two orders of prompts ([`plan`]), the first prompt with the smallest key.
fn by_turn(r: &Request) -> (i32, u64) {
    (r.priority, r.turn)
}

fn by_rows_left(r: &Request, tokens: u32) -> (i32, u32, u64) {
    (r.priority, tokens, r.turn)
}

/// The prompt that is read next, and the rows it has left, where a step wider than `piece` rows
/// holds one prompt alone (a *pass*): the rule of [`plan`] from one step to the next. The prompt
/// whose turn it is and the one with the fewest rows left get the steps in turn: the first unless
/// the step before was its pass (`last`), else the second.
///
/// A prompt of at most `piece` rows is read beside a pass too, in its pauses. One that needs a
/// pass can only go between two, so where such a one is shorter than the prompt whose turn it is,
/// it goes before those.
pub fn next_alone(requests: &[Request], piece: u32, last: Option<SeqId>) -> Option<(SeqId, u32)> {
    let prompts = || {
        requests.iter().filter_map(|r| match r.want {
            Want::Prefill { tokens } if tokens > 0 => Some((r, tokens)),
            _ => None,
        })
    };
    let (turn, left) = prompts().min_by_key(|(r, _)| by_turn(r))?;
    if last != Some(turn.seq) || left <= piece {
        return Some((turn.seq, left));
    }
    let shortest = |alone: bool| {
        prompts()
            .filter(|&(r, tokens)| r.priority == turn.priority && (tokens > piece) == alone)
            .min_by_key(|&(r, tokens)| by_rows_left(r, tokens))
            .map(|(r, tokens)| (r.seq, tokens))
    };
    shortest(true)
        .filter(|(seq, _)| *seq != turn.seq)
        .or_else(|| shortest(false))
        .or(Some((turn.seq, left)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits { max_rows: 64, shared_rows: 64, prefill_rows_with_windows: 24 };

    fn window(seq: u32, drafts: u32) -> Request {
        let want = Want::Window { drafts };
        Request { seq: SeqId(seq), want, waited_steps: 0, turn: 0, priority: 0 }
    }

    /// A prompt of `tokens` rows that came when `read` prompt rows had been read.
    fn prefill(seq: u32, tokens: u32, read: u64) -> Request {
        let want = Want::Prefill { tokens };
        let turn = read + u64::from(tokens);
        Request { seq: SeqId(seq), want, waited_steps: 0, turn, priority: 0 }
    }

    fn part(seq: u32, rows: u32, kind: PartKind) -> Part {
        Part { seq: SeqId(seq), rows, kind }
    }

    #[test]
    fn a_prompt_alone_gets_the_whole_step() {
        let plan = plan(&[prefill(1, 1000, 0)], &LIMITS);
        assert_eq!(plan.parts, [part(1, 64, PartKind::Prefill { completes: false })]);
        let last = super::plan(&[prefill(1, 40, 0)], &LIMITS);
        assert_eq!(last.parts, [part(1, 40, PartKind::Prefill { completes: true })]);
    }

    #[test]
    fn windows_of_unequal_length_share_a_step_with_a_bounded_slice_of_a_prompt() {
        let requests = [prefill(9, 5000, 0), window(1, 2), window(2, 0), window(3, 5)];
        let plan = plan(&requests, &LIMITS);
        assert_eq!(
            plan.parts,
            [
                part(1, 3, PartKind::Window),
                part(2, 1, PartKind::Window),
                part(3, 6, PartKind::Window),
                part(9, 24, PartKind::Prefill { completes: false }),
            ]
        );
        assert_eq!(plan.rows(), 34);
    }

    #[test]
    fn every_generating_sequence_gets_its_token_before_anyone_gets_drafts() {
        let limits = Limits { max_rows: 5, ..LIMITS };
        let requests = [window(1, 4), window(2, 4), window(3, 4), prefill(9, 100, 0)];
        let plan = plan(&requests, &limits);
        assert_eq!(
            plan.parts,
            [
                part(1, 3, PartKind::Window),
                part(2, 1, PartKind::Window),
                part(3, 1, PartKind::Window)
            ]
        );

        // More generating sequences than rows: the ones that waited go first.
        let limits = Limits { max_rows: 2, ..LIMITS };
        let mut requests = [window(1, 0), window(2, 0), window(3, 0)];
        requests[2].waited_steps = 1;
        let plan = super::plan(&requests, &limits);
        assert_eq!(plan.parts, [part(3, 1, PartKind::Window), part(1, 1, PartKind::Window)]);
    }

    #[test]
    fn short_prompts_go_first() {
        let requests = [prefill(1, 500, 0), prefill(2, 10, 0), prefill(3, 30, 0)];
        let plan = plan(&requests, &LIMITS);
        assert_eq!(
            plan.parts,
            [
                part(2, 10, PartKind::Prefill { completes: true }),
                part(3, 30, PartKind::Prefill { completes: true }),
                part(1, 24, PartKind::Prefill { completes: false }),
            ]
        );
    }

    /// Two long prompts whose turns have come long ago, and short ones that came just now: the
    /// long one whose turn is first gets half of the step and what the short ones leave, and
    /// they the other half. (Until 2026-12-25 the long ones were read to their ends first, on a
    /// 27B about 20 s for 30 000 rows.)
    #[test]
    fn a_long_prompt_whose_turn_has_come_leaves_half_of_the_step_to_short_ones() {
        let (first, second) = (prefill(1, 5000, 0), prefill(2, 7000, 0));
        let one = plan(&[first, second, prefill(3, 12, 90_000)], &LIMITS);
        assert_eq!(
            one.parts,
            [
                part(3, 12, PartKind::Prefill { completes: true }),
                part(1, 52, PartKind::Prefill { completes: false }),
            ]
        );
        let short = |seq| prefill(seq, 20, 90_000);
        let many = plan(&[first, second, short(3), short(4), short(5)], &LIMITS);
        assert_eq!(
            many.parts,
            [
                part(3, 20, PartKind::Prefill { completes: true }),
                part(4, 12, PartKind::Prefill { completes: false }),
                part(1, 32, PartKind::Prefill { completes: false }),
            ]
        );
        // The prompt that has the turn and the fewest rows left goes whole before any other.
        let last = plan(&[prefill(1, 60, 0), prefill(2, 70, 0)], &LIMITS);
        assert_eq!(
            last.parts,
            [
                part(1, 60, PartKind::Prefill { completes: true }),
                part(2, 4, PartKind::Prefill { completes: false }),
            ]
        );
    }

    /// Reads the prompts of `waiting` until number 0 is read, `next` giving the rows of each
    /// step, one of 100 rows coming for each that ends but number 0. Returns the rows of later
    /// ones before the first step of number 0, and from it to its end; and the steps from it.
    fn read_beside_turns(
        mut waiting: Vec<Request>,
        mut next: impl FnMut(&[Request]) -> Vec<(SeqId, u32)>,
    ) -> (u32, u32, u32) {
        let (mut read, mut seq) = (0u64, 100);
        let (mut before, mut beside, mut steps) = (0, 0, 0);
        while waiting.iter().any(|r| r.seq.0 == 0) {
            let parts = next(&waiting);
            steps += u32::from(steps > 0 || parts.iter().any(|p| p.0.0 == 0));
            for (of, rows) in parts {
                read += u64::from(rows);
                match of.0 {
                    0 => {}
                    100.. if steps == 0 => before += rows,
                    _ if steps > 0 => beside += rows,
                    _ => {}
                }
                let at = waiting.iter().position(|r| r.seq == of).unwrap();
                let Want::Prefill { tokens } = waiting[at].want else { unreachable!() };
                waiting[at].want = Want::Prefill { tokens: tokens - rows };
                if tokens == rows {
                    waiting.remove(at);
                    if of.0 != 0 {
                        waiting.push(prefill(seq, 100, read));
                        seq += 1;
                    }
                }
            }
        }
        (before, beside, steps)
    }

    /// Seven agents' turns of 100 rows, one always ready when another was read, and one prompt
    /// of 1000 rows: about as many rows of turns that came later go ahead of it, and then it is
    /// read in at most twice the steps it takes alone, in one step as in forty.
    #[test]
    fn a_long_prompt_waits_for_its_own_length_and_is_read_in_twice_its_time() {
        for widest in [4096, 300, 50] {
            let limits = Limits { max_rows: widest, shared_rows: widest, ..LIMITS };
            let mut waiting: Vec<Request> = vec![prefill(0, 1000, 0)];
            waiting.extend((1..8).map(|seq| prefill(seq, 100, 0)));
            let (before, beside, steps) = read_beside_turns(waiting, |waiting| {
                let parts = plan(waiting, &limits).parts;
                parts.iter().map(|p| (p.seq, p.rows)).collect()
            });
            assert!(before <= 1000, "{before} later rows before it, {widest} a step");
            assert!(beside <= 1000 + widest, "{beside} rows beside it, {widest} a step");
            assert!(steps <= 2 * 1000u32.div_ceil(widest) + 1, "{steps} steps of {widest}");
        }
    }

    /// The same where a step holds one prompt: a prompt of ten passes and turns that need one
    /// each. After its turn has come every second pass is its own, and none of the turns waits
    /// for more than one of them. Until 2026-12-25 they waited for all ten.
    #[test]
    fn passes_of_a_long_prompt_and_of_others_take_turns() {
        let mut waiting: Vec<Request> = vec![prefill(0, 1000, 0)];
        waiting.extend((1..4).map(|seq| prefill(seq, 100, 0)));
        let (mut last, mut passes) = (None, Vec::new());
        let (before, _, _) = read_beside_turns(waiting, |waiting| {
            let (seq, left) = next_alone(waiting, 10, last).unwrap();
            last = Some(seq);
            passes.push(seq.0);
            vec![(seq, left.min(100))]
        });
        assert!((600..=1000).contains(&before), "{before} later rows before it: {passes:?}");
        let first = passes.iter().position(|seq| *seq == 0).unwrap();
        // Its last pass, no longer than theirs, follows the one before.
        for (i, seq) in passes[first..passes.len() - 1].iter().enumerate() {
            assert_eq!(*seq == 0, i % 2 == 0, "{passes:?}");
        }
    }

    #[test]
    fn a_pass_goes_to_the_turn_and_then_to_the_fewest_rows_left() {
        let long = prefill(1, 5000, 0);
        let last = Some(SeqId(1));
        let next = |others: &[Request], last| {
            let requests: Vec<Request> = [&[long], others].concat();
            next_alone(&requests, 50, last).map(|(seq, rows)| (seq.0, rows))
        };
        assert_eq!(next_alone(&[window(1, 0)], 50, None), None);
        // Alone it goes on; a short one is read between its passes.
        assert_eq!(next(&[], last), Some((1, 5000)));
        assert_eq!(next(&[prefill(2, 40, 9000)], None), Some((1, 5000)));
        assert_eq!(next(&[prefill(2, 40, 9000)], last), Some((2, 40)));
        // One that needs a pass goes before the short one, which its pauses are for; a longer
        // one than what is left of the first waits for all of it.
        let (short, turn) = (prefill(2, 40, 9000), prefill(3, 300, 9000));
        assert_eq!(next(&[short, turn], last), Some((3, 300)));
        assert_eq!(next(&[short, prefill(3, 6000, 9000)], last), Some((2, 40)));
        assert_eq!(next(&[prefill(3, 6000, 9000)], last), Some((1, 5000)));
        // A worse priority waits for the better one's passes, all of them.
        let worse = Request { priority: 1, ..turn };
        assert_eq!(next(&[worse], last), Some((1, 5000)));
    }

    #[test]
    fn a_better_priority_goes_first_in_every_kind_of_row() {
        let urgent = |mut r: Request| {
            r.priority = -1;
            r
        };
        // A long prompt of a better priority goes before a short one, and
        // before one of the default priority that came long before it.
        let requests = [prefill(1, 10, 900), urgent(prefill(2, 500, 900)), prefill(3, 30, 0)];
        let plan = plan(&requests, &LIMITS);
        assert_eq!(plan.parts, [part(2, 64, PartKind::Prefill { completes: false })]);

        // Too few rows for every newest token: the better priority's first,
        // whoever waited longer; its drafts too.
        let limits = Limits { max_rows: 3, ..LIMITS };
        let mut waited = window(1, 4);
        waited.waited_steps = 5;
        let requests = [waited, urgent(window(2, 4)), window(3, 0)];
        let plan = super::plan(&requests, &Limits { max_rows: 2, ..limits });
        assert_eq!(plan.parts, [part(2, 1, PartKind::Window), part(1, 1, PartKind::Window)]);
        let limits = Limits { max_rows: 4, ..LIMITS };
        let plan = super::plan(&[window(1, 4), urgent(window(2, 4))], &limits);
        assert_eq!(plan.parts, [part(2, 3, PartKind::Window), part(1, 1, PartKind::Window)]);
    }

    #[test]
    fn a_step_wider_than_the_shared_rows_holds_one_sequence() {
        // A model that borrows memory for a step wider than 16 rows: a prompt
        // alone takes the widest step; two prompts, or a prompt beside a
        // generating sequence, share a step of 16 rows at most, the shortest
        // prompt first.
        let limits = Limits { shared_rows: 16, ..LIMITS };
        let alone = plan(&[prefill(1, 500, 0)], &limits);
        assert_eq!(alone.parts, [part(1, 64, PartKind::Prefill { completes: false })]);
        let two = plan(&[prefill(1, 500, 0), prefill(2, 10, 0)], &limits);
        assert_eq!(
            two.parts,
            [
                part(2, 10, PartKind::Prefill { completes: true }),
                part(1, 6, PartKind::Prefill { completes: false }),
            ]
        );
        assert!(two.rows() <= 16);
        let short = plan(&[prefill(1, 5, 0), prefill(2, 10, 0)], &limits);
        assert_eq!(short.rows(), 15, "steps within the shared rows are as before");
        let mixed = plan(&[prefill(5, 40, 0), window(1, 0)], &limits);
        assert_eq!(
            mixed.parts,
            [part(1, 1, PartKind::Window), part(5, 15, PartKind::Prefill { completes: false })]
        );
    }

    #[test]
    fn nothing_to_do_is_an_empty_plan() {
        assert_eq!(plan(&[], &LIMITS), Plan::default());
        assert_eq!(plan(&[prefill(1, 0, 0)], &LIMITS).rows(), 0);
    }
}
