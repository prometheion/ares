//! `strftime_now`: the date and the time in a prompt.
//!
//! The time is UTC. The formats are those of C's `strftime` in the C locale that a template has
//! a use for; [`unknown`] finds any other when the template is loaded.

use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

const DAYS: [&str; 7] =
    ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// The seconds since 1970 now.
pub(super) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs())
}

/// The first conversion of `format` that [`write()`] does not know, `%` included.
pub(super) fn unknown(format: &str) -> Option<String> {
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.next() {
                Some(kind) if "YmdejBbAaHIMSpyFT%".contains(kind) => {}
                Some(kind) => return Some(format!("%{kind}")),
                None => return Some("%".to_owned()),
            }
        }
    }
    None
}

/// The moment `seconds` after the start of 1970, written by `format`, whose conversions are all
/// known ([`unknown`]).
pub(super) fn write(format: &str, seconds: u64) -> String {
    let (days, second) = (seconds / 86_400, seconds % 86_400);
    let (hour, minute, second) = (second / 3600, second / 60 % 60, second % 60);
    let (year, month, day) = date(days);
    // 1970 began on a Thursday.
    let week_day = DAYS[((days + 4) % 7) as usize];
    let month_name = MONTHS[month as usize - 1];
    let twelve = if hour % 12 == 0 { 12 } else { hour % 12 };
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        // Writing to a string does not fail.
        let _ = match chars.next().unwrap_or('%') {
            'Y' => write!(out, "{year}"),
            'y' => write!(out, "{:02}", year % 100),
            'm' => write!(out, "{month:02}"),
            'd' => write!(out, "{day:02}"),
            'e' => write!(out, "{day:2}"),
            'j' => write!(out, "{:03}", days - days_before(year) + 1),
            'B' => write!(out, "{month_name}"),
            'b' => write!(out, "{}", &month_name[..3]),
            'A' => write!(out, "{week_day}"),
            'a' => write!(out, "{}", &week_day[..3]),
            'H' => write!(out, "{hour:02}"),
            'I' => write!(out, "{twelve:02}"),
            'M' => write!(out, "{minute:02}"),
            'S' => write!(out, "{second:02}"),
            'p' => write!(out, "{}", if hour < 12 { "AM" } else { "PM" }),
            'F' => write!(out, "{year}-{month:02}-{day:02}"),
            'T' => write!(out, "{hour:02}:{minute:02}:{second:02}"),
            other => write!(out, "{other}"),
        };
    }
    out
}

/// The days from the start of 1970 to the start of `year`.
fn days_before(year: u64) -> u64 {
    let past = year - 1;
    past * 365 + past / 4 - past / 100 + past / 400 - 719_162
}

/// The year, month and day of the day `days` after 1 January 1970.
fn date(days: u64) -> (u64, u64, u64) {
    let mut year = 1970 + days / 366;
    while days_before(year + 1) <= days {
        year += 1;
    }
    let february = if days_before(year + 1) - days_before(year) == 366 { 29 } else { 28 };
    let mut day = days - days_before(year);
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if day < length {
            break;
        }
        day -= length;
        month += 1;
    }
    (year, month, day + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_moment_as_strftime_does() {
        // As `date -u -d @SECONDS +FORMAT` writes them.
        for (seconds, text) in [
            (0, "1970-01-01 00:00:00 Thursday 001 12 AM"),
            (951_782_400, "2000-02-29 00:00:00 Tuesday 060 12 AM"),
            (1_735_689_599, "2024-12-31 23:59:59 Tuesday 366 11 PM"),
            (1_735_689_600, "2025-01-01 00:00:00 Wednesday 001 12 AM"),
            (4_107_542_400, "2100-03-01 00:00:00 Monday 060 12 AM"),
        ] {
            assert_eq!(write("%F %T %A %j %I %p", seconds), text);
        }
        assert_eq!(
            write("%d %b %Y|%B %e, %y|%a|100%%", 1_767_225_600),
            "01 Jan 2026|January  1, 26|Thu|100%"
        );
        assert_eq!(unknown("%Y-%m-%d"), None);
        assert_eq!(unknown("%Y %Z").as_deref(), Some("%Z"));
        assert_eq!(unknown("%").as_deref(), Some("%"));
    }
}
