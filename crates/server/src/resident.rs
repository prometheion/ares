//! What the process holds in RAM, by kind (#343): `top` shows the resident memory of the
//! process, and that can pass `--ram` without the engine holding more than it may.
//!
//! - **Anonymous** memory is the engine's own: the page-locked memory the books count against
//!   `--ram` (the tier of experts, K and V beyond VRAM, the prompt cache in RAM, the buffers it
//!   needs to run), and ordinary allocations beside it (the driver's, the server's).
//! - **File-backed** pages are pages of files the process maps: the model's files, whose pages
//!   the loader reads weights through and the token embedding table is read from. They are the
//!   kernel's page cache: it drops them when it needs the memory, and `--ram` does not count
//!   them.
//! - **Shared** memory is the driver's and the kernel's shared mappings.
//!
//! `GET /metrics` reports each ([`gauges`]), and the log says when the process's memory passes
//! the server's limit by more than the driver's and the server's own allocations beside the books
//! (a GiB, or a sixteenth of the limit), and which kind passed it ([`watch`], [`next`]):
//! anonymous memory past it is memory outside the books, which is a bug, and the log warns.

use std::time::Duration;

use ares_core::units::Bytes;

/// The kinds of the process's memory, in bytes (Linux: `/proc/self/status`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resident {
    /// `RssAnon`: the engine's own memory, page-locked or not.
    pub anonymous: u64,
    /// `RssFile`: pages of files the process maps, which the kernel may drop.
    pub file: u64,
    /// `RssShmem`: shared memory.
    pub shared: u64,
    /// `VmSwap`: anonymous memory the kernel moved to swap.
    pub swapped: u64,
}

impl Resident {
    /// The kinds in the text of `/proc/<pid>/status`; `None` without them.
    pub fn parse(status: &str) -> Option<Self> {
        let field = |name: &str| {
            status.lines().find_map(|line| {
                let value = line.strip_prefix(name)?.strip_prefix(':')?;
                let kib: u64 = value.trim().strip_suffix("kB")?.trim().parse().ok()?;
                Some(kib * 1024)
            })
        };
        Some(Self {
            anonymous: field("RssAnon")?,
            file: field("RssFile")?,
            shared: field("RssShmem")?,
            swapped: field("VmSwap").unwrap_or(0),
        })
    }

    /// This process's, where the system says (Linux).
    pub fn of_this_process() -> Option<Self> {
        Self::parse(&std::fs::read_to_string("/proc/self/status").ok()?)
    }

    /// What `top` shows as resident.
    pub fn resident(&self) -> u64 {
        self.anonymous + self.file + self.shared
    }
}

/// How far the memory may pass the limit before the log says so: the driver's and the
/// server's ordinary allocations, a few hundred MiB, lie beside the books, and the books fill the
/// limit.
fn slack(limit: u64) -> u64 {
    (1u64 << 30).max(limit / 16)
}

/// How far the process's memory is past the limit, in the order the log rises through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Past {
    /// Within the limit and its slack.
    Within,
    /// The resident memory is past them, the engine's own memory is not: pages of files.
    Files,
    /// The engine's own memory, with what of it is in swap, is past them: memory outside the
    /// books.
    Own,
}

impl Past {
    /// Where `now` is against `limit` with `margin` beyond it.
    fn of(now: &Resident, limit: u64, margin: u64) -> Self {
        if now.anonymous + now.swapped > limit + margin {
            Past::Own
        } else if now.resident() > limit + margin {
            Past::Files
        } else {
            Past::Within
        }
    }
}

/// What the log says after a look that found `now` against the limit `limit`, when it last said
/// `said`: where it says the memory is now, and the line (`true`: a warning), if any. It rises at
/// once past the limit and its slack, and falls back only once the memory is below the limit and
/// half the slack, so a process near the line is told once.
pub fn next(said: Past, now: &Resident, limit: u64) -> (Past, Option<(bool, String)>) {
    let rises = Past::of(now, limit, slack(limit));
    if rises > said {
        return (rises, Some(line(rises, now, limit)));
    }
    let falls = Past::of(now, limit, slack(limit) / 2);
    if falls < said {
        let text = (falls == Past::Within).then(|| {
            (
                false,
                format!(
                    "the process's memory is within --ram {} again: {} resident, {} of it the \
                     engine's own, and {} in swap",
                    Bytes(limit),
                    Bytes(now.resident()),
                    Bytes(now.anonymous),
                    Bytes(now.swapped)
                ),
            )
        });
        return (falls, text);
    }
    (said, None)
}

/// The line for memory `past` the limit `limit`.
fn line(past: Past, now: &Resident, limit: u64) -> (bool, String) {
    let swapped = match now.swapped {
        0 => String::new(),
        bytes => format!(", and {} in swap", Bytes(bytes)),
    };
    match past {
        Past::Own => (
            true,
            format!(
                "the process holds {} of anonymous memory{swapped}, more than --ram {} allows: \
                 memory the engine's books do not count (#343); beside it {} of mapped file pages \
                 and {} shared",
                Bytes(now.anonymous),
                Bytes(limit),
                Bytes(now.file),
                Bytes(now.shared)
            ),
        ),
        Past::Files | Past::Within => (
            false,
            format!(
                "the process's resident memory, {}, is above --ram {}: {} of it are pages of the \
                 files it maps (the model's files), which the kernel drops when it needs the \
                 memory, and {} shared; the engine's own memory is {}{swapped}",
                Bytes(now.resident()),
                Bytes(limit),
                Bytes(now.file),
                Bytes(now.shared),
                Bytes(now.anonymous)
            ),
        ),
    }
}

/// The gauges of `GET /metrics`: the process's resident memory by kind, and what is in swap.
/// Empty where the system does not say.
pub fn gauges() -> String {
    let Some(now) = Resident::of_this_process() else { return String::new() };
    format!(
        "# HELP ares_process_resident_bytes The process's resident memory by kind: anonymous (the \
         engine's own, page-locked or not), file (pages of the files it maps, which the kernel \
         drops when it needs the memory and --ram does not count), shared\n# TYPE \
         ares_process_resident_bytes gauge\nares_process_resident_bytes{{kind=\"anonymous\"}} \
         {}\nares_process_resident_bytes{{kind=\"file\"}} {}\n\
         ares_process_resident_bytes{{kind=\"shared\"}} {}\n# HELP ares_process_swapped_bytes \
         The process's anonymous memory in swap\n# TYPE ares_process_swapped_bytes gauge\n\
         ares_process_swapped_bytes {}\n",
        now.anonymous, now.file, now.shared, now.swapped
    )
}

/// How often [`watch`] looks.
const EVERY: Duration = Duration::from_secs(10);

/// Looks at the process's memory every ten seconds against the server's limit `limit` (its
/// `--ram` for all models together, [`crate::models::Models::ram`]; none: no look) and logs what
/// [`next`] says. Runs until the server ends.
pub async fn watch(limit: Option<u64>) {
    let Some(limit) = limit else { return };
    let mut said = Past::Within;
    loop {
        tokio::time::sleep(EVERY).await;
        let Some(now) = Resident::of_this_process() else { continue };
        let (now_said, line) = next(said, &now, limit);
        said = now_said;
        match line {
            Some((true, text)) => tracing::warn!("{text}"),
            Some((false, text)) => tracing::info!("{text}"),
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATUS: &str = "Name:\tares\nVmRSS:\t 9437184 kB\nRssAnon:\t 6291456 kB\n\
                          RssFile:\t 3072000 kB\nRssShmem:\t   73728 kB\nVmSwap:\t  524288 kB\n";

    #[test]
    fn the_kinds_are_read_from_the_status_text() {
        let r = Resident::parse(STATUS).unwrap();
        assert_eq!(r.anonymous, 6 << 30);
        assert_eq!(r.file, 3_072_000 * 1024);
        assert_eq!(r.shared, 72 << 20);
        assert_eq!(r.swapped, 512 << 20);
        assert!(Resident::parse("Name:\tares\n").is_none());
    }

    #[test]
    fn file_pages_past_the_limit_are_said_and_anonymous_memory_past_it_is_warned_of() {
        let gib = 1u64 << 30;
        let limit = 8 * gib;
        let at = |anonymous: u64, file: u64, swapped: u64| Resident {
            anonymous,
            file,
            shared: 0,
            swapped,
        };
        // The books fill the limit, and the driver's allocations lie beside them: nothing said.
        assert_eq!(
            next(Past::Within, &at(limit + gib / 2, gib / 4, 0), limit),
            (Past::Within, None)
        );
        // File pages take it past the limit and its slack: said, not warned of.
        let (past, line) = next(Past::Within, &at(7 * gib, 3 * gib, 0), limit);
        let (warn, text) = line.unwrap();
        assert!(past == Past::Files && !warn, "{text}");
        assert!(text.contains("the kernel drops"), "{text}");
        // Anonymous memory with what is in swap past them: warned of.
        let (past, line) = next(Past::Files, &at(8 * gib, 0, 2 * gib), limit);
        assert_eq!(past, Past::Own);
        assert!(line.unwrap().0);
    }

    /// #343: a process near the line was told every ten seconds that it was above it and within
    /// it again. Once said, a level holds until the memory is below the limit and half the slack.
    #[test]
    fn a_process_near_the_line_is_told_once() {
        let gib = 1u64 << 30;
        let limit = 10 * gib;
        let at = |anonymous: u64| Resident { anonymous, file: 0, shared: 0, swapped: 0 };
        let mut said = Past::Within;
        let mut lines = 0;
        for anonymous in [11 * gib + 1, 11 * gib - 1, 11 * gib + 1, 10 * gib + gib / 2 + 1] {
            let (now, line) = next(said, &at(anonymous), limit);
            said = now;
            lines += usize::from(line.is_some());
        }
        assert_eq!((said, lines), (Past::Own, 1));
        let (now, line) = next(said, &at(10 * gib), limit);
        assert_eq!(now, Past::Within);
        assert!(line.unwrap().1.contains("within --ram"));
    }
}
