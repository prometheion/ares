//! The requests that run, as the log for people tells of them ([`say`](mod@crate::say)).
//!
//! A request has one line when it is done ([`done`]). It has one before that only where somebody
//! would wonder: when it waits for its turn, and while a long prompt is read, every
//! [`READS_EVERY`]. All of them together have one line every [`WRITES_EVERY`] that sums up who
//! writes, reads and waits. Every line of a request begins with its number and has the same
//! columns, so that the eye can follow one where several run:
//!
//! ```text
//! 03:07:01  #4    reading   read    8272 +      0 cached   1244 tok/s | 68 %, 3 s left | beside it 3 write 118 tok/s
//! 03:07:07  #4    done      read   12112 +      0 cached   1392 tok/s | wrote    8   48.7 tok/s | first token 8.7 s
//! 03:07:11        running   4 write 118 tok/s together, 1 waits
//! ```
//!
//! The bridge says what a request does; the one thread that watches over what takes long
//! ([`crate::progress`]) looks every second whether a line is due ([`look`]).

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ares_api::{DecisionResult, FinishReason, Progress, RequestId, Usage};

use crate::bridge::Timings;
use crate::say;
use crate::say::{number, of_model, time};

/// A request that waits this long for its turn has a line.
const WAITS: Duration = Duration::from_secs(2);
/// A prompt that is read this long has a line, and another each time it has passed again.
const READS_EVERY: Duration = Duration::from_secs(5);
/// How often a line sums up the replies that are written.
const WRITES_EVERY: Duration = Duration::from_secs(10);

/// One request.
struct Row {
    model: String,
    since: Instant,
    /// The last report of its prompt, and when it came.
    prompt: Option<(Progress, Instant)>,
    written: u32,
    /// The log has said that it waits.
    waits: bool,
}

/// The requests that run, by their ids.
struct Board {
    rows: BTreeMap<u64, Row>,
    /// The tokens all requests have written.
    written: u64,
    /// The last line that summed them up: when, and the tokens then.
    summed: Option<(Instant, u64)>,
}

static BOARD: Mutex<Board> = Mutex::new(Board { rows: BTreeMap::new(), written: 0, summed: None });

fn board() -> MutexGuard<'static, Board> {
    BOARD.lock().unwrap_or_else(|e| e.into_inner())
}

/// The request `id` was handed to the engine.
pub(crate) fn began(id: RequestId, model: &str) {
    board().add(id, model, Instant::now());
    crate::progress::watch();
}

/// How far its prompt has got.
pub(crate) fn reads(id: RequestId, progress: &Progress) {
    if let Some(row) = board().rows.get_mut(&id.0) {
        row.prompt = Some((*progress, Instant::now()));
    }
}

/// It has written `tokens` so far.
pub(crate) fn writes(id: RequestId, tokens: u32) {
    board().writes(id, tokens);
}

/// It has left the engine.
pub(crate) fn ended(id: RequestId) {
    board().rows.remove(&id.0);
}

/// Whether nothing runs.
pub(crate) fn none() -> bool {
    board().rows.is_empty()
}

/// Says what is due.
pub(crate) fn look() {
    let due = board().due(Instant::now());
    for line in due {
        say!("{line}");
    }
}

impl Board {
    fn add(&mut self, id: RequestId, model: &str, now: Instant) {
        if self.rows.is_empty() {
            self.summed = Some((now, self.written));
        }
        let model = model.to_owned();
        self.rows.insert(id.0, Row { model, since: now, prompt: None, written: 0, waits: false });
    }

    fn writes(&mut self, id: RequestId, tokens: u32) {
        if let Some(row) = self.rows.get_mut(&id.0) {
            self.written += u64::from(tokens.saturating_sub(row.written));
            row.written = tokens;
        }
    }

    /// The lines that are due at `now`.
    fn due(&mut self, now: Instant) -> Vec<String> {
        let mut lines = Vec::new();
        let running = self.rows.values().filter(|row| row.prompt.is_some()).count();
        for (id, row) in &mut self.rows {
            if row.prompt.is_none() && !row.waits && now.duration_since(row.since) >= WAITS {
                row.waits = true;
                let what =
                    format!("for its turn: {running} run{}", if running == 1 { "s" } else { "" });
                lines.push(of_request(*id, "waits", &(what + &of_model(&row.model))));
            }
        }
        let (at, before) = self.summed.unwrap_or((now, self.written));
        let passed = now.duration_since(at);
        // The prompt that has been read the longest.
        let long = |row: &&Row| {
            row.written == 0
                && row.prompt.is_some_and(|(p, said)| {
                    p.processed < p.total && p.elapsed + now.duration_since(said) >= READS_EVERY
                })
        };
        let reading = self.rows.iter().filter(|(_, row)| long(row)).min_by_key(|(_, r)| r.since);
        let every = if reading.is_some() { READS_EVERY } else { WRITES_EVERY };
        let writes = self.rows.values().any(|row| row.written > 0);
        if passed < every || (reading.is_none() && !writes) {
            return lines;
        }
        let rate = (self.written - before) as f64 / passed.as_secs_f64();
        match reading {
            Some((id, row)) => {
                let (progress, _) = row.prompt.expect("it is read");
                let beside = match self.others(Some(*id), rate) {
                    others if others.is_empty() => others,
                    others => format!(" | beside it {others}"),
                };
                let what = format!("{}{beside}{}", read_so_far(&progress), of_model(&row.model));
                lines.push(of_request(*id, "reading", &what));
            }
            None => lines.push(format!("{:6}{:<10}{}", "", "running", self.others(None, rate))),
        }
        self.summed = Some((now, self.written));
        lines
    }

    /// What the requests but `without` do: `3 write 118 tok/s together, 1 reads its prompt, 1
    /// waits`.
    fn others(&self, without: Option<u64>, rate: f64) -> String {
        let of = |is: &dyn Fn(&Row) -> bool| {
            self.rows.iter().filter(|(id, row)| Some(**id) != without && is(row)).count()
        };
        let writing = of(&|row| row.written > 0);
        let reading = of(&|row| row.written == 0 && row.prompt.is_some());
        let waiting = of(&|row| row.prompt.is_none());
        let mut said = Vec::new();
        match writing {
            0 => {}
            1 => said.push(format!("1 writes {rate:.0} tok/s")),
            n => said.push(format!("{n} write {rate:.0} tok/s together")),
        }
        for (n, one, more) in
            [(reading, "reads its prompt", "read their prompts"), (waiting, "waits", "wait")]
        {
            if n > 0 {
                said.push(format!("{n} {}", if n == 1 { one } else { more }));
            }
        }
        said.join(", ")
    }
}

/// A line of the request `id`: its number, what it does, and `what` of it.
fn of_request(id: u64, does: &str, what: &str) -> String {
    format!("{:<6}{does:<10}{what}", format!("#{}", number(id)))
}

/// The columns of a prompt: the tokens the engine read, those the cache gave, and the speed.
fn read(read: u32, cached: u32, took: Duration) -> String {
    let rate = match took.as_secs_f64() {
        seconds if seconds > 0.0 && read > 0 => format!("{:.0}", f64::from(read) / seconds),
        _ => "-".to_owned(),
    };
    format!("read {read:>7} + {cached:>6} cached {rate:>6} tok/s")
}

/// A prompt that is being read: its columns, the share that is done and the time that is left.
fn read_so_far(p: &Progress) -> String {
    let done = p.processed.saturating_sub(p.cached);
    let share = 100.0 * f64::from(p.processed) / f64::from(p.total.max(1));
    let left = match done {
        0 => String::new(),
        done => {
            let each = p.elapsed.div_f64(f64::from(done));
            format!(", {} left", time(each.mul_f64(f64::from(p.total - p.processed))))
        }
    };
    format!("{} | {share:.0} % of {}{left}", read(done, p.cached, p.elapsed), p.total)
}

/// The line of a request of `model` that ended by `finish`.
pub(crate) fn done(id: RequestId, model: &str, finish: FinishReason, usage: &Usage, t: &Timings) {
    let took = |ms: f64| Duration::from_secs_f64(ms.max(0.0) / 1e3);
    // What the engine ran again of the cached tokens was read, not saved.
    let again = usage.replayed_prompt_tokens;
    let cached = t.cached_tokens.saturating_sub(again);
    let mut said = read(t.prompt_tokens + again, cached, took(t.prompt_ms));
    let rate = t.generated_per_second().map_or("-".to_owned(), |rate| format!("{rate:.1}"));
    said.push_str(&format!(" | wrote {:>6} {rate:>6} tok/s", t.generated_tokens));
    said.push_str(&format!(" | first token {}", time(took(t.first_ms))));
    if let Some((proposed, accepted)) = t.drafts.filter(|(proposed, _)| *proposed > 0) {
        let share = 100.0 * accepted as f64 / proposed as f64;
        said.push_str(&format!(" | drafts {share:.0} % right"));
    }
    if let Some(queued) = usage.queued.filter(|queued| *queued >= Duration::from_secs(1)) {
        said.push_str(&format!(" | waited {}", time(queued)));
    }
    said.push_str(match finish {
        FinishReason::Stop => " | stop",
        FinishReason::StopString(_) => " | stop string",
        FinishReason::Length => " | length limit",
        FinishReason::Cancelled => " | cancelled",
    });
    say!("{}{}", of_request(id.0, "done", &said), of_model(model));
}

/// The line of a decision of `model`, which writes no tokens.
pub(crate) fn decided(id: RequestId, model: &str, result: &DecisionResult, took: Duration) {
    let usage = &result.usage;
    let new = usage.prompt_tokens.saturating_sub(usage.cached_prompt_tokens);
    let read = read(new, usage.cached_prompt_tokens, took);
    let n = result.answers.len();
    let what = format!("{read} | decided {n} question{}", if n == 1 { "" } else { "s" });
    say!("{}{}", of_request(id.0, "done", &what), of_model(model));
}

/// The text of a request with `--log-text`: its `prompt` or its `reply`.
pub(crate) fn text(id: RequestId, which: &str, text: &str) {
    say!("{}", of_request(id.0, which, text).replace('\n', "\\n"));
}

/// The line of a request of `model` that was cut off after `took`: its client went away, or the
/// server stops.
pub(crate) fn cut_off(
    id: RequestId,
    model: &str,
    prompt: Option<Progress>,
    written: u32,
    took: Duration,
) {
    let read = match prompt {
        Some(p) => read(p.processed.saturating_sub(p.cached), p.cached, p.elapsed),
        None => read(0, 0, Duration::ZERO),
    };
    let what = format!("{read} | wrote {written:>6} | after {}", time(took));
    say!("{}{}", of_request(id.0, "cancelled", &what), of_model(model));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress(total: u32, cached: u32, processed: u32, seconds: u64) -> Progress {
        Progress { total, cached, processed, elapsed: Duration::from_secs(seconds) }
    }

    fn board() -> Board {
        Board { rows: BTreeMap::new(), written: 0, summed: None }
    }

    /// The numbers of requests count from 1 here: `number` counts from the process's first id.
    fn id(n: u64) -> RequestId {
        RequestId(n.wrapping_sub(number(0)))
    }

    #[test]
    fn four_agents_have_one_line_every_ten_seconds() {
        let mut board = board();
        let start = Instant::now();
        let at = |seconds: u64| start + Duration::from_secs(seconds);
        for n in 1..=4 {
            board.add(id(n), "m", start);
        }
        let mut lines = Vec::new();
        for second in 1..=60 {
            for n in 1..=3 {
                board.rows.get_mut(&id(n).0).unwrap().prompt =
                    Some((progress(100, 0, 100, 1), start));
                board.writes(id(n), 10 * second);
            }
            lines.extend(board.due(at(u64::from(second))));
        }
        assert_eq!(lines[0], "#4    waits     for its turn: 3 run");
        assert_eq!(lines.len(), 1 + 6, "{lines:#?}");
        assert!(
            lines[1..].iter().all(|l| l == "      running   3 write 30 tok/s together, 1 waits"),
            "{lines:#?}"
        );
    }

    #[test]
    fn one_long_prompt_at_a_time_has_lines_and_the_others_stand_in_them() {
        let mut board = board();
        let start = Instant::now();
        let at = |seconds: u64| start + Duration::from_secs(seconds);
        for n in 1..=3 {
            board.add(id(n), "m", at(n));
        }
        let mut lines = Vec::new();
        for second in 4..=20u32 {
            let now = at(u64::from(second));
            let mut reads = |n: u64, p: Progress| {
                board.rows.get_mut(&id(n).0).unwrap().prompt = Some((p, now));
            };
            reads(1, progress(100, 0, 100, 1));
            reads(2, progress(42_000, 2_000, 2_000 * second, u64::from(second)));
            reads(3, progress(42_000, 0, 1_000 * second, u64::from(second)));
            board.writes(id(1), 20 * second);
            lines.extend(board.due(now));
        }
        // The first from the fifth second of the prompt on, then every five.
        assert_eq!(lines.len(), 3, "{lines:#?}");
        assert!(lines.iter().all(|line| line.starts_with("#2    reading   read ")), "{lines:#?}");
        assert!(
            lines[2].contains(
                " | 76 % of 42000, 5.3 s left | beside it 1 writes 20 tok/s, 1 reads its prompt"
            ),
            "{lines:#?}"
        );
    }

    #[test]
    fn a_short_request_has_no_line_before_its_end() {
        let mut board = board();
        let start = Instant::now();
        board.add(id(1), "m", start);
        board.rows.get_mut(&id(1).0).unwrap().prompt = Some((progress(48, 0, 48, 0), start));
        for second in 1..=9 {
            board.writes(id(1), 40 * second);
            assert!(board.due(start + Duration::from_secs(u64::from(second))).is_empty());
        }
    }

    #[test]
    fn the_lines_of_the_ends_have_the_same_columns() {
        let usage = |prompt, cached, queued| Usage {
            prompt_tokens: prompt,
            cached_prompt_tokens: cached,
            queued: Some(Duration::from_secs(queued)),
            ..Usage::default()
        };
        let timings = |prompt, cached, generated, drafts| Timings {
            prompt_tokens: prompt,
            cached_tokens: cached,
            prompt_ms: 8_698.6,
            first_ms: 8_710.0,
            generated_tokens: generated,
            generated_ms: 1_000.0,
            drafts,
            output_hash: None,
        };
        let said = crate::say::tests::told(|| {
            let end =
                |n, finish, usage, timings: Timings| done(id(n), "m", finish, &usage, &timings);
            end(1, FinishReason::Length, usage(12_112, 0, 0), timings(12_112, 0, 9, Some((3, 3))));
            end(12, FinishReason::Stop, usage(3_633, 1_669, 12), timings(1_964, 1_669, 301, None));
            let replayed = Usage { replayed_prompt_tokens: 16, ..usage(100, 40, 0) };
            end(13, FinishReason::Stop, replayed, timings(60, 40, 9, None));
            cut_off(id(3), "m", None, 0, Duration::from_millis(3_200));
        });
        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(
            lines,
            [
                "#1    done      read   12112 +      0 cached   1392 tok/s | wrote      9    8.0 \
                 tok/s | first token 8.7 s | drafts 100 % right | length limit",
                "#12   done      read    1964 +   1669 cached    226 tok/s | wrote    301  300.0 \
                 tok/s | first token 8.7 s | waited 12 s | stop",
                "#13   done      read      76 +     24 cached      9 tok/s | wrote      9    8.0 \
                 tok/s | first token 8.7 s | stop",
                "#3    cancelled read       0 +      0 cached      - tok/s | wrote      0 | after \
                 3.2 s",
            ]
        );
    }
}
