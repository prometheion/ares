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
//! `GET /metrics` reports each ([`gauges`]), and the log says once when the resident memory
//! passes the server's limit, and which kind passed it ([`watch`]). Anonymous memory well past
//! the limit is memory outside the books, which is a bug: the log warns.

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

/// How far anonymous memory, in RAM or swapped out, may pass the limit before the log calls it
/// memory outside the books: the driver's and the server's ordinary allocations, a few hundred
/// MiB, are not counted in `--ram`.
fn slack(limit: u64) -> u64 {
    (1u64 << 30).max(limit / 16)
}

/// What the log says of `now` against the limit `limit`: `None` while the resident memory is
/// within it; else whether it is a warning (anonymous memory past the limit by more than the
/// slack) and the line.
pub fn line(now: &Resident, limit: u64) -> Option<(bool, String)> {
    if now.resident() <= limit && now.anonymous + now.swapped <= limit {
        return None;
    }
    let own = now.anonymous + now.swapped;
    if own > limit + slack(limit) {
        return Some((
            true,
            format!(
                "the process holds {} of anonymous memory ({} of it in swap), more than --ram {} \
                 allows: memory the engine's books do not count (#343); beside it {} of mapped \
                 file pages and {} shared",
                Bytes(own),
                Bytes(now.swapped),
                Bytes(limit),
                Bytes(now.file),
                Bytes(now.shared)
            ),
        ));
    }
    Some((
        false,
        format!(
            "the process's resident memory, {}, is above --ram {}: {} of it are pages of the files \
             it maps (the model's files), which the kernel drops when it needs the memory, and \
             {} shared; the engine's own memory is {}{}",
            Bytes(now.resident()),
            Bytes(limit),
            Bytes(now.file),
            Bytes(now.shared),
            Bytes(now.anonymous),
            if now.swapped > 0 {
                format!(", and {} in swap", Bytes(now.swapped))
            } else {
                "".into()
            }
        ),
    ))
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

/// Looks at the process's memory every ten seconds against the limit `limit` gives (none: no
/// look) and logs [`line`] when what it says changes in kind: within the limit, above it with
/// file pages, or anonymous memory past it. Runs until the server ends.
pub async fn watch(limit: impl Fn() -> Option<u64>) {
    let mut said: Option<Option<bool>> = None;
    loop {
        tokio::time::sleep(EVERY).await;
        let (Some(limit), Some(now)) = (limit(), Resident::of_this_process()) else { continue };
        let line = line(&now, limit);
        let kind = line.as_ref().map(|(warn, _)| *warn);
        let before = said.replace(kind);
        if before == Some(kind) {
            continue;
        }
        match line {
            Some((true, text)) => tracing::warn!("{text}"),
            Some((false, text)) => tracing::info!("{text}"),
            None if before.is_some() => tracing::info!(
                "the process's resident memory, {}, is within --ram {} again",
                Bytes(now.resident()),
                Bytes(limit)
            ),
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
        let within = Resident { anonymous: 5 * gib, file: gib / 2, ..Default::default() };
        assert_eq!(line(&within, 8 * gib), None);
        // File pages take it past the limit: said, not warned of.
        let files = Resident { anonymous: 7 * gib, file: 3 * gib, ..Default::default() };
        let (warn, text) = line(&files, 8 * gib).unwrap();
        assert!(!warn, "{text}");
        assert!(text.contains("the kernel drops"), "{text}");
        // Anonymous memory (with what is in swap) past the limit and its slack: warned of.
        let own = Resident { anonymous: 8 * gib, swapped: 2 * gib, ..Default::default() };
        let (warn, text) = line(&own, 8 * gib).unwrap();
        assert!(warn, "{text}");
        // Within the slack it is said only.
        let near = Resident { anonymous: 8 * gib + gib / 2, ..Default::default() };
        assert!(!line(&near, 8 * gib).unwrap().0);
    }
}
