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

/// Over how long what RAM writes ahead is compared while it lacks buffers
/// without a break: a drive that has as much before it afterwards as at the
/// start took less than the engine gave it, and is behind. The time alone says
/// nothing: when RAM fills up, everything only it holds is due at once, as many
/// gigabytes as RAM was given, and a drive that keeps up works through them for
/// as long as it takes, while nothing waits for them.
const COMPARED: Duration = Duration::from_secs(30);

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
    /// While what is written ahead lacks buffers: when it was last compared, and
    /// the bytes that waited for the drive then.
    lacks: Option<(Instant, u64)>,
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

    /// What RAM writes ahead lacks buffers now, with so many bytes `waiting` for
    /// the drive, or has them (`None`). Nothing waits for it, but a drive that
    /// takes less than comes ([`COMPARED`]) is behind: it would write at its full
    /// rate for ever, most of it for nothing. `true` when that is news for the
    /// log.
    pub fn ahead(&mut self, waiting: Option<u64>, now: Instant) -> bool {
        let Some(waiting) = waiting else {
            self.lacks = None;
            return false;
        };
        let (since, before) = *self.lacks.get_or_insert((now, waiting));
        if now.saturating_duration_since(since) < COMPARED {
            return false;
        }
        self.lacks = Some((now, waiting));
        waiting >= before && self.short(now)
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
    fn a_drive_that_works_a_burst_off_is_not_behind_however_long_it_takes() {
        const GB: u64 = 1 << 30;
        let start = Instant::now();
        let mut pace = Pace::new(ms(500), start);
        // RAM fills up with 60 GB that only it holds: a drive that takes 236 MB/s of them while
        // the engine makes 100 MB/s anew lacks buffers for over seven minutes.
        let mut waiting = 60 * GB;
        for second in 0..440 {
            assert!(!pace.ahead(Some(waiting), start + ms(second * 1000)), "{second}");
            assert!(!pace.behind(start + ms(second * 1000)));
            waiting -= 136 * (1 << 20);
        }
        assert!(!pace.ahead(None, start + ms(440_000)));
        // One that takes no more than comes is behind after the first comparison.
        let start = start + ms(500_000);
        assert!(!pace.ahead(Some(3 * GB), start));
        assert!(!pace.ahead(Some(2 * GB), start + ms(15_000)));
        assert!(pace.ahead(Some(3 * GB), start + ms(30_000)));
        assert!(pace.behind(start + ms(30_000)));
        // Buffers that were there in between begin it anew.
        let start = start + ms(3_600_000);
        assert!(!pace.ahead(Some(GB), start));
        assert!(!pace.ahead(None, start + ms(20_000)));
        assert!(!pace.ahead(Some(GB), start + ms(31_000)));
        assert!(!pace.behind(start + ms(31_000)));
    }
}
