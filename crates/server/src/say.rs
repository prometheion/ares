//! The log as a person reads it: short lines beside the full log.
//!
//! The server says two things of what it does. The **full log** has every decision with its
//! numbers and fields, for a report of a problem and for programs; the **short form** has what
//! somebody at a terminal wants to know, one plain line each. A line for people is written with
//! [`say!`](crate::say!), under a target of its own ([`PEOPLE`]), so a line of the full log never
//! turns up on the terminal by itself. Warnings and errors are for both.
//!
//! - [`Short`] writes the short form: the local time, the level only where it is not INFO, the
//!   sentence, and no fields. A sentence of several lines is set off by a rule above and below.
//! - [`for_people`] and [`in_full`] say which events each form takes. The full log takes of the
//!   lines for people those with a field `event`, which say what it has not said otherwise.
//! - A request has a short number (`number`) in place of its id.
//!
//! `main.rs` says which form goes where (`start_log`).

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use tracing::field::{Field, Visit};
use tracing::{Event, Level, Metadata, Subscriber};
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::registry::LookupSpan;

/// The target of the lines for people. A filter that names the server's crate has them too.
pub const PEOPLE: &str = "ares_server::people";

/// Writes a line for people: as `tracing::info!`, whose fields only the full log shows.
#[macro_export]
macro_rules! say {
    ($($what:tt)+) => {{
        $crate::say::spoke();
        ::tracing::info!(target: $crate::say::PEOPLE, $($what)+)
    }};
}

/// Writes a line that is for people and has its place in the full log too, as it is.
#[macro_export]
macro_rules! tell {
    ($($what:tt)+) => {{
        ::tracing::info!($($what)+);
        $crate::say!($($what)+)
    }};
}

/// Notes that a line for people is written now, which is one of the load this thread runs.
pub fn spoke() {
    crate::progress::spoke();
}

/// Whether the server offers several models, so that a line names the one it is about.
static SEVERAL: AtomicBool = AtomicBool::new(false);

/// Lines name their model from now on: the server offers several.
pub fn name_models() {
    SEVERAL.store(true, Ordering::Relaxed);
}

/// Whether lines name their model.
pub(crate) fn names_models() -> bool {
    SEVERAL.load(Ordering::Relaxed)
}

/// `model` as the end of a line, where lines name it.
pub(crate) fn of_model(model: &str) -> String {
    match names_models() {
        true => format!(" | {}", name(model)),
        false => String::new(),
    }
}

/// `model` as people call it: the parts of a file are one model.
pub(crate) fn name(model: &str) -> &str {
    model.split("-00001-of-").next().unwrap_or(model)
}

/// The first id of a request this process gave.
static FIRST: AtomicU64 = AtomicU64::new(0);

/// The ids of requests count up from `id`.
pub(crate) fn numbers_from(id: u64) {
    FIRST.store(id, Ordering::Relaxed);
}

/// The number of the request `id` in the lines for people: the first of the process is 1.
pub(crate) fn number(id: u64) -> u64 {
    id.wrapping_sub(FIRST.load(Ordering::Relaxed)).wrapping_add(1)
}

/// A time for people: `8.2 s`, `48 s`, `5 min 20 s`, `2 h 5 min`.
pub(crate) fn time(time: Duration) -> String {
    let seconds = time.as_secs();
    let whole = time.subsec_millis() == 0;
    match (seconds / 3600, seconds / 60 % 60, seconds % 60) {
        (0, 0, s) if s < 10 && !whole => format!("{:.1} s", time.as_secs_f64()),
        (0, 0, s) => format!("{s} s"),
        (0, m, s) => format!("{m} min {s} s"),
        (h, m, _) => format!("{h} h {m} min"),
    }
}

/// Whether the short form has an event of this kind.
pub fn for_people(event: &Metadata<'_>) -> bool {
    let has = |field| event.fields().field(field).is_some();
    event.target() == PEOPLE
        // Told once: a request that failed by the refusal its client got, and a failure that ends
        // the server by its last line.
        || (*event.level() <= Level::WARN && !has("request") && !has("ends"))
}

/// Whether the full log, as text or as JSON, has an event of this kind.
pub fn in_full(event: &Metadata<'_>) -> bool {
    event.target() != PEOPLE || event.fields().field("event").is_some()
}

/// The fields of a warning whose value its sentence may leave to them.
const TELLING: [&str; 4] = ["error", "why", "reason", "place"];

/// What an event says to people.
#[derive(Default)]
struct Said {
    message: String,
    more: String,
}

impl Visit for Said {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}"),
            "id" => self.more.push_str(&format!(" (request {value:?})")),
            name if TELLING.contains(&name) => {
                let value = format!("{value:?}");
                if !self.message.contains(&value) {
                    self.more.push_str(&format!(": {value}"));
                }
            }
            _ => {}
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_debug(field, &format_args!("{value}"));
    }
}

/// `text` with every `request <id>` by its number ([`number`]).
fn numbered(text: &str) -> String {
    const BEFORE: &str = "request ";
    let mut parts = text.split(BEFORE);
    let mut said = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        said.push_str(BEFORE);
        let id = part.get(..16).and_then(|id| u64::from_str_radix(id, 16).ok());
        match id {
            Some(id) => said.push_str(&format!("#{}{}", number(id), &part[16..])),
            None => said.push_str(part),
        }
    }
    said
}

/// `said` without what would steer a terminal, which may come from a client: its control characters
/// are written out.
fn plain(said: &str) -> String {
    let mut plain = String::with_capacity(said.len());
    for c in said.chars() {
        match c.is_control() {
            true => plain.extend(c.escape_default()),
            false => plain.push(c),
        }
    }
    plain
}

/// One event in the short form, with its end of line. Only what the server says itself has several
/// lines: in a warning or an error they are written as one.
fn line(at: &str, level: Level, said: &str, colors: bool) -> String {
    if level == Level::INFO && said.contains('\n') {
        let rule = "=".repeat(78);
        let indented = |line: &str| format!("  {}", plain(line)).trim_end().to_owned() + "\n";
        let said = said.lines().map(indented).collect::<String>();
        return format!("\n{at}  {}\n{said}{rule}\n\n", &rule[at.len() + 2..]);
    }
    let said = plain(said);
    let (word, color) = match level {
        Level::ERROR => ("ERROR: ", "\x1b[31m"),
        Level::WARN => ("WARNING: ", "\x1b[33m"),
        _ => ("", ""),
    };
    match colors && !word.is_empty() {
        true => format!("{at}  {color}{word}\x1b[0m{said}\n"),
        false => format!("{at}  {word}{said}\n"),
    }
}

/// The local time of day.
fn clock() -> String {
    // SAFETY: `time` and `localtime_r` write only to what they are given, which is theirs; a
    // `tm` of zeros is one.
    let now = unsafe {
        let mut now: libc::tm = std::mem::zeroed();
        let seconds = libc::time(std::ptr::null_mut());
        libc::localtime_r(&seconds, &mut now);
        now
    };
    format!("{:02}:{:02}:{:02}", now.tm_hour, now.tm_min, now.tm_sec)
}

/// Writes the events of [`for_people`] in the short form.
#[derive(Debug, Clone, Copy)]
pub struct Short;

impl<S, N> FormatEvent<S, N> for Short
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let mut said = Said::default();
        event.record(&mut said);
        let text = numbered(&(said.message + &said.more));
        // Of loads that only try something the last one's are said, when it serves.
        if *event.metadata().level() == Level::WARN
            && crate::load::of_one_load(event.metadata().target())
            && crate::progress::keeps(&text)
        {
            return Ok(());
        }
        let colors = writer.has_ansi_escapes();
        writer.write_str(&line(&clock(), *event.metadata().level(), &text, colors))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::io::Write;
    use std::sync::Once;

    use tracing_subscriber::filter::filter_fn;
    use tracing_subscriber::prelude::*;

    use super::*;

    thread_local! {
        /// What this thread logged: in the short form, and in the full one.
        static LOGGED: RefCell<[Vec<u8>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) };
    }

    /// The writer of one of the two forms.
    struct Lines(usize);

    impl Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            LOGGED.with_borrow_mut(|logged| logged[self.0].extend_from_slice(bytes));
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// What `run` logs on this thread: in the short form, and in the full one as JSON. The log is
    /// the process's, since one of a thread misses lines while other tests run.
    pub(crate) fn logged(run: impl FnOnce()) -> (String, String) {
        static LOG: Once = Once::new();
        LOG.call_once(|| {
            let people = tracing_subscriber::fmt::layer().with_ansi(false).event_format(Short);
            let details = tracing_subscriber::fmt::layer().json();
            tracing_subscriber::registry()
                .with(people.with_writer(|| Lines(0)).with_filter(filter_fn(for_people)))
                .with(details.with_writer(|| Lines(1)).with_filter(filter_fn(in_full)))
                .with(tracing_subscriber::filter::LevelFilter::INFO)
                .init();
        });
        LOGGED.take();
        run();
        let [short, full] = LOGGED.take().map(|lines| String::from_utf8(lines).unwrap());
        (short, full)
    }

    /// The short form of `run` without the time of its lines.
    pub(crate) fn told(run: impl FnOnce()) -> String {
        let without = |line: &str| line.get(10..).unwrap_or(line).to_owned() + "\n";
        logged(run).0.lines().map(without).collect()
    }

    #[test]
    fn the_short_form_has_the_lines_for_people_and_what_is_wrong() {
        let (short, full) = logged(|| {
            tracing::info!(bytes = 7, "the ledger holds 47 reservations");
            say!("Context   65536 tokens");
            say!(event = "ready", seconds = 18, "Ready     after 18 s");
            tracing::warn!(error = %"the disk is full", fd = 3, "the profile is not written");
            tracing::error!("the engine failed: {}", "out of memory");
        });
        let lines: Vec<&str> = short.lines().map(|line| &line[10..]).collect();
        assert_eq!(
            lines,
            [
                "Context   65536 tokens",
                "Ready     after 18 s",
                "WARNING: the profile is not written: the disk is full",
                "ERROR: the engine failed: out of memory",
            ]
        );
        let clock = short.as_bytes();
        assert!(clock[2] == b':' && clock[5] == b':' && clock[8] == b' ', "{short}");
        // The full log has every line but the one that only repeats for people.
        assert_eq!(full.lines().count(), 4, "{full}");
        assert!(!full.contains("Context") && full.contains("\"event\":\"ready\""), "{full}");
        assert!(full.contains("47 reservations") && full.contains("\"seconds\":18"), "{full}");
    }

    #[test]
    fn several_lines_at_once_are_set_off_by_a_rule_which_the_json_does_not_have() {
        let (short, full) =
            logged(|| say!(event = "first_start", "FIRST START\nIt takes a while."));
        let lines: Vec<&str> = short.lines().collect();
        assert_eq!(lines[0], "");
        assert!(lines[1][8..].starts_with("  =====") && lines[4].starts_with("====="), "{short}");
        assert_eq!(lines[1].len(), lines[4].len(), "{short}");
        assert_eq!(lines[2..4], ["  FIRST START", "  It takes a while."]);
        assert!(!full.contains("====") && full.lines().count() == 1, "{full}");
    }

    #[test]
    fn a_failed_request_is_told_once_and_by_its_number() {
        // Ids count up from the first the process gives.
        let first = 0x18f4_0e69_62b8_c7df_u64;
        let id = format!("{first:016x}");
        let (short, _) = logged(|| {
            tracing::warn!(request = %id, "request {id} finished (refused): too long");
            tracing::warn!("POST /v1/chat/completions: 400 too_long (request {id}): too long");
            tracing::warn!(id = %id, "the client is too slow");
        });
        let n = number(first);
        assert_eq!(short.lines().count(), 2, "{short}");
        assert!(short.contains(&format!("400 too_long (request #{n}): too long")), "{short}");
        assert!(short.contains(&format!("the client is too slow (request #{n})")), "{short}");
        assert_eq!(numbered("the request was refused"), "the request was refused");
    }

    /// What a client sends cannot steer the terminal, nor write a line of its own.
    #[test]
    fn the_text_of_a_client_stays_text() {
        let (short, _) = logged(|| {
            let model = "x\u{1b}[2J\u{9b}\n06:31:30  Ready     after 1 s";
            tracing::warn!("POST /v1/chat/completions: 404 model_not_found: no model '{model}'");
        });
        assert!(short.contains(r"'x\u{1b}[2J\u{9b}\n06:31:30  Ready     after 1 s'"), "{short}");
        assert_eq!(short.matches(|c: char| c.is_control()).count(), 1, "{short}");
    }

    #[test]
    fn a_time_is_said_as_people_say_it() {
        let said = |seconds: f64| time(Duration::from_secs_f64(seconds));
        assert_eq!(said(0.34), "0.3 s");
        assert_eq!(said(1.0), "1 s");
        assert_eq!(said(48.6), "48 s");
        assert_eq!(said(320.0), "5 min 20 s");
        assert_eq!(said(7500.0), "2 h 5 min");
    }

    #[test]
    fn a_terminal_gets_colors_for_warnings_only() {
        assert_eq!(line("03:06:18", Level::INFO, "Ready", true), "03:06:18  Ready\n");
        assert_eq!(line("03:06:18", Level::WARN, "slow", false), "03:06:18  WARNING: slow\n");
        assert!(line("03:06:18", Level::ERROR, "broken", true).contains("\x1b[31mERROR: \x1b[0m"));
    }
}
