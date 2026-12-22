//! The bytes the levels on SSD wrote in the last day, by the hour, for the write budget
//! (`--cache-write-budget`) and the log.
//!
//! The count is the drive's, not one load's: every level on one directory adds what it wrote
//! to a small file in it ([`FILE`]) and reads what the others added, under a lock on the file,
//! once a minute and when it closes. A model that is unloaded and loaded again, an engine that
//! restarts, and two models on one directory therefore share one day's budget (review 2 of
//! the ssdwrites lane: counted in memory per load, every reload began a new day at zero). A
//! level sees what the others wrote up to a minute late, so a day may end that much above the
//! budget.

use std::collections::BTreeMap;
use std::fs::{OpenOptions, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The file in the cache's directory that holds the bytes of each hour of the last day: a line
/// `<hour since the Unix epoch> <bytes>` for each.
pub(super) const FILE: &str = "written-hours";

/// How often a level reads the file and adds its own bytes to it, in seconds.
const EVERY: u64 = 60;

const HOUR: u64 = 3600;
const HOURS_A_DAY: u64 = 24;

/// Seconds since the Unix epoch, the clock of [`WrittenDay`].
pub(super) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs())
}

/// The bytes written in each hour of the last day, by hours since the Unix epoch.
#[derive(Debug)]
pub(in crate::cache) struct WrittenDay {
    /// By every level on the directory: what the file held when it was last read, with what
    /// this level wrote since.
    hours: BTreeMap<u64, u64>,
    /// This level's bytes that the file does not have yet.
    unsaved: BTreeMap<u64, u64>,
    /// This level's bytes of the hours the log has not been told of ([`WrittenDay::ended`]).
    untold: BTreeMap<u64, u64>,
    /// The file shared by the levels on the directory; `None`: this level's count only.
    file: Option<PathBuf>,
    /// When the file was last looked at, in seconds since the epoch.
    looked: Option<u64>,
    /// Somebody looks at it now ([`WrittenDay::due`]).
    away: bool,
}

/// A look at the file: another thread's work, since a drive that is busy can take seconds for it
/// ([`WrittenDay::due`]).
pub(super) struct DayWork {
    path: PathBuf,
    unsaved: BTreeMap<u64, u64>,
    now: u64,
}

/// What a look at the file came to, for [`WrittenDay::looked`].
pub(super) struct DayDone {
    unsaved: BTreeMap<u64, u64>,
    now: u64,
    hours: io::Result<Option<BTreeMap<u64, u64>>>,
}

impl DayWork {
    /// Reads what the other levels wrote and adds this level's bytes; a file that another level
    /// has locked is waited for with `wait` and left alone otherwise.
    pub(super) fn run(self, wait: bool) -> DayDone {
        let Self { path, unsaved, now } = self;
        let hours = merge(&path, &unsaved, now / HOUR, wait);
        DayDone { unsaved, now, hours }
    }
}

impl WrittenDay {
    /// The day as the file `file` has it at `now`, in seconds since the epoch.
    pub(super) fn new(file: Option<PathBuf>, now: u64) -> Self {
        let mut day = Self {
            hours: BTreeMap::new(),
            unsaved: BTreeMap::new(),
            untold: BTreeMap::new(),
            file,
            looked: None,
            away: false,
        };
        day.sync(now, true);
        day
    }

    /// This level wrote `bytes` at `now`.
    pub(super) fn add(&mut self, bytes: u64, now: u64) {
        let hour = now / HOUR;
        for hours in [&mut self.hours, &mut self.unsaved, &mut self.untold] {
            *hours.entry(hour).or_default() += bytes;
        }
    }

    /// The bytes written in the last 24 hours and in the hour that runs, by every level on the
    /// directory as far as this one knows.
    pub(super) fn sums(&mut self, now: u64) -> (u64, u64) {
        let hour = now / HOUR;
        self.forget(hour);
        (self.hours.values().sum(), self.hours.get(&hour).copied().unwrap_or(0))
    }

    /// The log's line of what the drive took, once for the hours that ended with something
    /// written since it was last told: this level's bytes in them, how many hours that was
    /// (from the first of them to the hour that runs), and the day's bytes of every level up
    /// to the hour that runs. Every hour that ended is told, however long the engine did not
    /// ask (review 3: only the hour just before was, so a session that wrote and then idled
    /// for more than an hour was never told).
    pub(super) fn ended(&mut self, now: u64) -> Option<(u64, u64, u64)> {
        let hour = now / HOUR;
        let running = self.untold.split_off(&hour);
        let ended = std::mem::replace(&mut self.untold, running);
        let first = *ended.keys().next()?;
        let bytes: u64 = ended.values().sum();
        self.forget(hour);
        let day = self.hours.range(..hour).map(|(_, bytes)| bytes).sum();
        (bytes > 0).then_some((bytes, hour - first, day))
    }

    /// Forgets what is more than a day older than `hour`.
    fn forget(&mut self, hour: u64) {
        let first = (hour + 1).saturating_sub(HOURS_A_DAY);
        self.hours = self.hours.split_off(&first);
        self.unsaved = self.unsaved.split_off(&first);
    }

    /// Reads what the other levels on the directory wrote and adds this level's to the file, as
    /// the level opens and closes (`now_too`: at once, waiting for the lock) or when that is due.
    pub(super) fn sync(&mut self, now: u64, now_too: bool) {
        if now_too {
            self.looked = None;
        }
        if let Some(work) = self.due(now) {
            self.looked(work.run(now_too));
        }
    }

    /// The look at the file that is due, once a minute: whoever runs it tells the day what it
    /// came to ([`WrittenDay::looked`]), and none is due before that. A file another level has
    /// locked is tried at the next call; one that cannot be read or written leaves the count as
    /// it is, this level's own since.
    pub(super) fn due(&mut self, now: u64) -> Option<DayWork> {
        self.forget(now / HOUR);
        let path = self.file.clone()?;
        if self.away || self.looked.is_some_and(|looked| now < looked + EVERY) {
            return None;
        }
        self.away = true;
        Some(DayWork { path, unsaved: std::mem::take(&mut self.unsaved), now })
    }

    /// Takes in what a look at the file came to. What the level wrote meanwhile counts on.
    pub(super) fn looked(&mut self, done: DayDone) {
        self.away = false;
        let add = |hours: &mut BTreeMap<u64, u64>, more: &BTreeMap<u64, u64>| {
            for (hour, bytes) in more {
                *hours.entry(*hour).or_default() += bytes;
            }
        };
        let DayDone { unsaved, now, hours } = done;
        let locked = matches!(hours, Ok(None));
        match hours {
            Ok(Some(mut hours)) => {
                add(&mut hours, &self.unsaved);
                self.hours = hours;
            }
            Ok(None) | Err(_) => add(&mut self.unsaved, &unsaved),
        }
        if !locked {
            self.looked = Some(now);
        }
    }
}

/// Adds `unsaved` to the day the file at `path` holds and returns the sum, the hours before the
/// day of `hour` left out; `None` when another level holds the lock and `wait` is not set.
fn merge(
    path: &Path,
    unsaved: &BTreeMap<u64, u64>,
    hour: u64,
    wait: bool,
) -> io::Result<Option<BTreeMap<u64, u64>>> {
    // The file is made with the first bytes to add: a directory nothing was written to keeps
    // none.
    let create = !unsaved.is_empty();
    let open = OpenOptions::new().read(true).write(true).create(create).truncate(false).open(path);
    let mut file = match open {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Some(BTreeMap::new())),
        file => file?,
    };
    match wait {
        true => file.lock()?,
        false => match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(e)) => return Err(e),
        },
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let first = (hour + 1).saturating_sub(HOURS_A_DAY);
    let mut hours = BTreeMap::new();
    // A line that does not read (a write cut short) is left out.
    for line in String::from_utf8_lossy(&bytes).lines() {
        let Some((at, written)) = line.split_once(' ') else { continue };
        if let (Ok(at), Ok(written)) = (at.parse::<u64>(), written.parse::<u64>())
            && at >= first
        {
            *hours.entry(at).or_default() += written;
        }
    }
    if !unsaved.is_empty() {
        for (at, written) in unsaved.range(first..) {
            *hours.entry(*at).or_default() += written;
        }
        let text: String = hours.iter().map(|(at, written)| format!("{at} {written}\n")).collect();
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(text.as_bytes())?;
    }
    Ok(Some(hours))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Some hour since the epoch, plus `hours` and `minutes`.
    fn at(hours: u64, minutes: u64) -> u64 {
        490_000 * HOUR + hours * HOUR + minutes * 60
    }

    #[test]
    fn a_day_of_writes_is_counted_by_the_hour_and_forgets_what_is_older() {
        let mut day = WrittenDay::new(None, at(0, 0));
        day.add(100, at(0, 10));
        day.add(50, at(0, 59));
        assert_eq!(day.sums(at(0, 59)), (150, 150));
        assert_eq!(day.ended(at(0, 59)), None, "the hour runs");
        day.add(7, at(1, 30));
        assert_eq!(day.sums(at(1, 30)), (157, 7));
        // The log hears of the hour that ended once.
        assert_eq!(day.ended(at(1, 31)), Some((150, 1, 150)));
        assert_eq!(day.ended(at(1, 40)), None);
        assert_eq!(day.ended(at(2, 1)), Some((7, 1, 157)));
        // An hour with nothing written is not told.
        assert_eq!(day.ended(at(3, 0)), None);
        // A day later the first hour is forgotten, the second not yet.
        assert_eq!(day.sums(at(24, 5)).0, 7);
        assert_eq!(day.sums(at(25, 5)).0, 0);
        day.add(1, at(100, 0));
        assert_eq!(day.sums(at(100, 0)), (1, 1));
        assert!(day.hours.len() <= 24);
    }

    #[test]
    fn what_is_written_while_another_thread_looks_at_the_file_counts() {
        let dir = std::env::temp_dir().join(format!("ares-written-look-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut day = WrittenDay::new(Some(dir.join(FILE)), at(0, 0));
        day.add(100, at(0, 1));
        let work = day.due(at(0, 1)).expect("a minute has passed");
        assert!(day.due(at(0, 9)).is_none(), "one look at a time");
        day.add(30, at(0, 9));
        assert_eq!(day.sums(at(0, 9)), (130, 130));
        day.looked(work.run(false));
        assert_eq!(day.sums(at(0, 9)), (130, 130));
        assert_eq!(day.unsaved.values().sum::<u64>(), 30);
        day.sync(at(0, 10), true);
        let mut again = WrittenDay::new(Some(dir.join(FILE)), at(0, 11));
        assert_eq!(again.sums(at(0, 11)), (130, 130));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hours_that_ended_while_nobody_asked_are_told_at_the_next_look() {
        // Review 3: hour 0's bytes were never told when the next look came after hour 1.
        let mut day = WrittenDay::new(None, at(0, 0));
        day.add(100, at(0, 10));
        assert_eq!(day.ended(at(2, 5)), Some((100, 2, 100)));
        assert_eq!(day.ended(at(2, 6)), None);
        day.add(5, at(3, 0));
        day.add(6, at(4, 0));
        assert_eq!(day.ended(at(9, 0)), Some((11, 6, 111)));
    }

    #[test]
    fn the_levels_on_one_directory_and_the_loads_after_count_one_day() {
        let dir = std::env::temp_dir().join(format!("ares-written-day-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(FILE);
        let start = at(0, 0);
        let mut one = WrittenDay::new(Some(file.clone()), start);
        let mut two = WrittenDay::new(Some(file.clone()), start);
        // Within the minute the file is not looked at; the level counts its own bytes.
        one.add(100, start + 10);
        one.sync(start + 30, false);
        assert_eq!(one.sums(start + 30), (100, 100));
        assert!(!file.exists(), "nothing was added to it yet");
        one.sync(at(0, 1), false);
        // The other level adds its bytes to the first's, and the first reads them a minute on.
        two.add(50, at(0, 2));
        two.sync(at(0, 2), false);
        assert_eq!(two.sums(at(0, 2)), (150, 150));
        assert_eq!(one.sums(at(0, 2)).0, 100);
        one.sync(at(0, 2), false);
        assert_eq!(one.sums(at(0, 2)).0, 150);
        // The first level closes; a model loaded again (or an engine restarted) goes on with
        // the day's bytes, not from zero (review 2).
        one.add(30, at(1, 5));
        one.sync(at(1, 5), true);
        drop(one);
        let mut again = WrittenDay::new(Some(file.clone()), at(1, 6));
        assert_eq!(again.sums(at(1, 6)), (180, 30));
        // A line cut short is left out; the rest counts.
        let (first, second) = (at(0, 0) / HOUR, at(1, 0) / HOUR);
        std::fs::write(&file, format!("{first} 180\n{second} 3\n{second} x")).unwrap();
        again.sync(at(2, 0), true);
        assert_eq!(again.sums(at(2, 0)).0, 183);
        // A day later the file forgets the first hour.
        again.add(1, at(24, 30));
        again.sync(at(24, 30), true);
        assert_eq!(again.sums(at(24, 30)).0, 4);
        assert_eq!(std::fs::read_to_string(&file).unwrap().lines().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
