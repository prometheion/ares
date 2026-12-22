//! How long the step loop may wait for the drive, and whether the drive keeps
//! up with what the cache gives it.

use std::time::{Duration, Instant};

/// The part of the time that the step loop may wait for the drive, once it has
/// waited [`super::SsdConfig::patience`] in a row: one in this many.
const SHARE: u32 = 100;

/// How long nothing may have lacked room before a drive that was behind counts
/// as keeping up again: twice as long each time it falls behind anew, between
/// these. A drive that is always slower than the engine is tried less and
/// less; one that was busy for a moment gets everything again soon.
const CALM: Duration = Duration::from_secs(30);
const CALM_MOST: Duration = Duration::from_secs(480);

/// How long what RAM writes ahead may lack buffers without a break before the
/// drive is behind too. When RAM fills up, everything only it holds is due at
/// once: gigabytes, which a drive that keeps up with the engine takes within
/// this, while nothing waits for them. (With two seconds a drive that wrote 235
/// MB/s, over three times what four agents gave it, counted as behind.)
const LACKS: Duration = Duration::from_secs(30);

/// See the module's documentation. The time comes from the caller.
#[derive(Debug)]
pub(super) struct Pace {
    /// The most the loop waits in a row, and what is left of it: it fills up
    /// again with the time, by [`SHARE`].
    most: Duration,
    left: Duration,
    filled: Instant,
    /// While the drive is behind: when something last lacked room.
    behind: Option<Instant>,
    /// How long that must be ago for the drive to keep up again, and when it
    /// last did.
    calm: Duration,
    kept_up: Option<Instant>,
    /// Since when what is written ahead lacks buffers.
    lacks: Option<Instant>,
}

impl Pace {
    pub fn new(most: Duration, now: Instant) -> Self {
        Self { most, left: most, filled: now, behind: None, calm: CALM, kept_up: None, lacks: None }
    }

    /// How long the loop may wait now.
    pub fn left(&mut self, now: Instant) -> Duration {
        let since = now.saturating_duration_since(self.filled);
        self.filled = self.filled.max(now);
        self.left = (self.left + since / SHARE).min(self.most);
        // A wait of less is no use to anybody.
        if self.left < Duration::from_millis(1) { Duration::ZERO } else { self.left }
    }

    /// The loop waited for `spent`.
    pub fn waited(&mut self, spent: Duration) {
        self.left = self.left.saturating_sub(spent);
    }

    /// Something found no room and the loop could not wait for it: the drive
    /// is behind. `true` when that is news for the log.
    pub fn short(&mut self, now: Instant) -> bool {
        if self.behind(now) {
            self.behind = Some(now);
            return false;
        }
        self.behind = Some(now);
        let again = self.kept_up.is_some_and(|at| now.saturating_duration_since(at) < CALM_MOST);
        self.calm = if again { (2 * self.calm).min(CALM_MOST) } else { CALM };
        !again
    }

    /// What RAM writes ahead lacks buffers now (`lacks`), or has them. Nothing
    /// waits for it, but a drive that never catches up is behind: it would write
    /// at its full rate for ever, most of it for nothing. `true` when that is
    /// news for the log.
    pub fn ahead(&mut self, lacks: bool, now: Instant) -> bool {
        if !lacks {
            self.lacks = None;
            return false;
        }
        let since = *self.lacks.get_or_insert(now);
        if now.saturating_duration_since(since) < LACKS {
            return false;
        }
        self.lacks = None;
        self.short(now)
    }

    /// Whether the drive is behind or was within [`CALM_MOST`].
    pub fn slow(&mut self, now: Instant) -> bool {
        self.behind(now)
            || self.kept_up.is_some_and(|at| now.saturating_duration_since(at) < CALM_MOST)
    }

    /// Whether the drive is behind.
    pub fn behind(&mut self, now: Instant) -> bool {
        let Some(last) = self.behind else { return false };
        if now.saturating_duration_since(last) < self.calm {
            return true;
        }
        self.behind = None;
        self.kept_up = Some(now);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    #[test]
    fn the_loop_waits_its_patience_once_and_then_one_part_in_a_hundred() {
        let start = Instant::now();
        let mut pace = Pace::new(ms(500), start);
        // A drive that never answers: a request to wait at every step of 10 ms for 200 s.
        let (mut at, mut waited) = (ms(0), ms(0));
        while at < ms(200_000) {
            let wait = pace.left(start + at);
            pace.waited(wait);
            waited += wait;
            at += wait + ms(10);
        }
        assert!(waited >= ms(2000), "{waited:?}");
        assert!(waited <= ms(500 + 2000), "{waited:?}");
        // A quiet time fills it up, and no more than that.
        assert_eq!(pace.left(start + at + ms(3_600_000)), ms(500));
    }

    #[test]
    fn a_drive_that_falls_behind_again_and_again_is_tried_less_and_less() {
        let start = Instant::now();
        let mut pace = Pace::new(ms(500), start);
        assert!(!pace.behind(start));
        assert!(pace.short(start), "the first time is news");
        // It lacks room once more: the calm counts from there.
        assert!(!pace.short(start + ms(20_000)));
        assert!(pace.behind(start + ms(49_000)));
        assert!(!pace.behind(start + ms(50_000)));
        // Behind again at once: twice as long, and no news.
        assert!(pace.slow(start + ms(51_000)));
        assert!(!pace.short(start + ms(51_000)));
        assert!(pace.behind(start + ms(51_000 + 59_000)));
        assert!(!pace.behind(start + ms(51_000 + 60_000)));
        // Long after that it is news again, and the calm is short.
        let later = start + ms(3_600_000);
        assert!(!pace.slow(later));
        assert!(pace.short(later));
        assert!(!pace.behind(later + CALM));
    }

    #[test]
    fn a_drive_that_takes_a_burst_in_time_is_not_behind_and_one_that_never_catches_up_is() {
        let start = Instant::now();
        let mut pace = Pace::new(ms(500), start);
        // Bursts that are through within half a minute each.
        for burst in 0..10 {
            let at = start + ms(burst * 30_000);
            assert!(!pace.ahead(true, at));
            assert!(!pace.ahead(true, at + ms(29_000)));
            assert!(!pace.ahead(false, at + ms(29_500)));
        }
        assert!(!pace.behind(start + ms(300_000)));
        // Buffers lack all the time.
        assert!(!pace.ahead(true, start + ms(400_000)));
        assert!(pace.ahead(true, start + ms(430_000)));
        assert!(pace.behind(start + ms(430_000)));
    }
}
