//! A download: what is there already, whether the rest fits, and the bytes that are missing.
//!
//! [`fetch()`] takes a list of files of one repository and returns when every one of them is in the
//! models directory, checked. A file that is ready costs nothing; one without a marker is hashed; one
//! whose bytes are in the directory under another name is linked; what is left is fetched, range by
//! range into a `.part` that a later call continues.
//!
//! A download is long and networks are not steady. Once something of a file is there, an outage is
//! waited out for a long while ([`Pace::patience`](crate::client::Pace); for an optional file, only
//! once a byte of it came in this fetch); what came is safe from a
//! crash and a loss of power (`part.rs`); and whatever ends the download, it says what is kept. A
//! file nobody asked for has a limit instead ([`Hub::unasked`]), and is given up as soon as the rate
//! says that it would take longer.

use std::borrow::Borrow;
use std::fs::{self, File as DiskFile};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use ares_core::units::Bytes;
use sha2::{Digest, Sha256};

use crate::client::{Event, Hub, Refused};
use crate::dir::{self, Dir, Kept, SPARE};
use crate::part::{self, Part};
use crate::table::{File, Source};

/// How often whoever waits for the network looks whether it was told to stop.
const LOOK: Duration = Duration::from_millis(50);

/// Why a file could not be had.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error(
        "{url} could not be fetched: {why}. Without the network, place the file by hand as {path} \
         and start again"
    )]
    NoNetwork { url: String, path: PathBuf, why: String },
    #[error(
        "{url} could not be fetched: the server answered {status}. Place the file by hand as {path}, \
         or name another"
    )]
    Status { url: String, path: PathBuf, status: u16 },
    #[error(
        "{url} was not fetched: {why}, and Ares fetches from Hugging Face and the hosts it names \
         alone"
    )]
    Redirect { url: String, why: String },
    #[error("the source no longer has the file this version of Ares names: {url} has {why}")]
    AnotherFile { url: String, why: String },
    #[error(
        "{url} arrived twice with another sha256 than the table's (with {found}, not {wanted}): the \
         download was deleted, and nothing of it is used"
    )]
    Checksum { url: String, found: String, wanted: String },
    #[error(
        "{path} is not the file the table names (its sha256 is {found}, not {wanted}): move it away, \
         or name it with --model {path}"
    )]
    NotTheFile { path: PathBuf, found: String, wanted: String },
    #[error(
        "too little disk space in {dir}: {need} are needed with {spare} to spare, and {free} are \
         free. Make room, or name another directory with --models-dir"
    )]
    Space { dir: PathBuf, need: Bytes, spare: Bytes, free: Bytes },
    #[error("another Ares downloads {path} now: start again when it is done")]
    Busy { path: PathBuf },
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    #[error(
        "{url}: {left} of it are left, which at {rate}/s take longer than the {} s a file nobody \
         asked for may hold up a load; what came is kept",
        limit.as_secs()
    )]
    TooSlow { url: String, left: Bytes, rate: Bytes, limit: Duration },
    #[error("the download was stopped; the same command goes on from what came of it")]
    Stopped,
}

/// What a fetch is doing.
#[derive(Debug, Clone, PartialEq)]
pub enum Progress<'a> {
    /// A file that is there is read once, to compare its sha256.
    Checking { path: &'a Path, bytes: u64 },
    /// The bytes were there under another name.
    Linked { path: &'a Path, from: &'a Path },
    /// A download begins, with `have` of its bytes there from an earlier one.
    Begins { url: &'a str, path: &'a Path, bytes: u64, have: u64 },
    /// All of it came with another sha256: the part is emptied and it begins again, once.
    Again { url: &'a str, found: &'a str },
    /// `have` of the file's `bytes` are there, `fetched` of them in the `time` since it began, the
    /// waits for the network not counted.
    Goes { path: &'a Path, bytes: u64, have: u64, fetched: u64, time: Duration },
    /// A try failed, and another follows in `wait`; `left` is how long it goes on trying without a
    /// new byte, where something of the file is there.
    Waits { url: &'a str, why: &'a str, wait: Duration, left: Option<Duration> },
    /// The file is there and was checked.
    Done { path: &'a Path, fetched: u64, time: Duration },
    /// The fetch ends with an error or a stop: `have` of the `bytes` of its files stay, with the part of
    /// an unfinished one at `path`, or its directory, and another fetch of them goes on from there.
    Kept { path: &'a Path, have: u64, bytes: u64 },
}

/// What a fetch tells its caller, again and again while it runs.
pub type Say<'a> = &'a mut dyn FnMut(Progress<'_>);

pub(crate) fn io_error(path: &Path) -> impl FnOnce(io::Error) -> FetchError + '_ {
    |source| FetchError::Io { path: path.to_owned(), source }
}

/// Brings `files` of `source` into `dir`, and returns their paths. `stop` ends it as soon as it is
/// set; what came of a file stays for the next call.
pub fn fetch<F: Borrow<File>>(
    hub: &Hub,
    dir: &Dir,
    source: &Source,
    files: &[F],
    stop: &AtomicBool,
    say: Say<'_>,
) -> Result<Vec<PathBuf>, FetchError> {
    let files: Vec<&File> = files.iter().map(Borrow::borrow).collect();
    let mut missing = Vec::new();
    for &file in &files {
        match dir.kept(source, file) {
            Kept::Ready => {}
            Kept::Unchecked => check(dir, source, file, stop, say)?,
            Kept::Missing if link(dir, source, file, say)? => {}
            Kept::Missing => missing.push(file),
        }
    }
    // All of it or nothing: a drive that holds half a model serves none.
    let need: u64 = missing.iter().map(|file| still_to_come(dir, source, file)).sum();
    has_room(dir, need)?;
    // The host was reached once a file of them came.
    let mut reached = false;
    for file in missing {
        let ended = download(hub, dir, source, file, reached, stop, say);
        if let Err(error) = ended {
            let have = files.iter().map(|file| dir.there(source, file)).sum();
            // The part of another process is no one's to speak of.
            if have > 0 && !matches!(error, FetchError::Busy { .. }) {
                let bytes = files.iter().map(|file| file.bytes).sum();
                let part = dir.part(source, file);
                let path = if part.exists() { part } else { dir.repository(source) };
                say(Progress::Kept { path: &path, have, bytes });
            }
            return Err(error);
        }
        reached = true;
    }
    Ok(files.iter().map(|file| dir.path(source, file)).collect())
}

/// The bytes of a file that its part does not hold yet.
fn still_to_come(dir: &Dir, source: &Source, file: &File) -> u64 {
    let have = fs::metadata(dir.part(source, file)).map_or(0, |part| part.len());
    file.bytes.saturating_sub(have)
}

/// Whether the directory's drive has `need` bytes and [`SPARE`] besides.
pub fn has_room(dir: &Dir, need: u64) -> Result<(), FetchError> {
    if need == 0 {
        return Ok(());
    }
    let free = dir.free().map_err(io_error(dir.root()))?;
    if free >= need.saturating_add(SPARE) {
        return Ok(());
    }
    Err(FetchError::Space {
        dir: dir.root().to_owned(),
        need: Bytes(need),
        spare: Bytes(SPARE),
        free: Bytes(free),
    })
}

/// A file that is there without its marker: the right sha256 (the table's, or an older one it takes)
/// gives it one.
fn check(
    dir: &Dir,
    source: &Source,
    file: &File,
    stop: &AtomicBool,
    say: Say<'_>,
) -> Result<(), FetchError> {
    let path = dir.path(source, file);
    let not_the_file = |found: String| FetchError::NotTheFile {
        path: path.clone(),
        found,
        wanted: file.sha256.to_owned(),
    };
    let mut disk = DiskFile::open(&path).map_err(io_error(&path))?;
    let metadata = disk.metadata().map_err(io_error(&path))?;
    if !metadata.is_file() || metadata.len() != file.bytes {
        return Err(not_the_file(format!("of {} bytes", metadata.len())));
    }
    say(Progress::Checking { path: &path, bytes: file.bytes });
    let mut hash = Sha256::new();
    dir::hash_rest(&mut disk, &mut hash, stop)
        .map_err(io_error(&path))?
        .ok_or(FetchError::Stopped)?;
    let found = dir::hex(hash);
    if !file.is(&found) {
        return Err(not_the_file(found));
    }
    dir.mark(source, file, &found, &metadata).map_err(io_error(&path))
}

/// Gives a file that is in the directory under another name this one too, where the drive has hard
/// links.
fn link(dir: &Dir, source: &Source, file: &File, say: Say<'_>) -> Result<bool, FetchError> {
    let Some(from) = dir.same_bytes(file) else { return Ok(false) };
    let path = dir.path(source, file);
    make_parent(&path)?;
    if fs::hard_link(&from, &path).is_err() {
        return Ok(false);
    }
    let metadata = fs::metadata(&path).map_err(io_error(&path))?;
    dir.mark(source, file, file.sha256, &metadata).map_err(io_error(&path))?;
    say(Progress::Linked { path: &path, from: &from });
    Ok(true)
}

fn make_parent(path: &Path) -> Result<(), FetchError> {
    let parent = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(io_error(parent))
}

/// Removes the parts of this path that are of another sha256: the table named another file when they
/// were begun. One that another process holds stays.
fn drop_other_parts(dir: &Dir, source: &Source, file: &File) {
    let path = dir.path(source, file);
    let own = dir.part(source, file);
    let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else { return };
    let head = format!("{}.", name.to_string_lossy());
    for entry in fs::read_dir(parent).into_iter().flatten().flatten() {
        let other = entry.path();
        let found = entry.file_name();
        let found = found.to_string_lossy();
        let hash = found.strip_prefix(&head).and_then(|rest| rest.strip_suffix(".part"));
        let ours = hash.is_some_and(|hash| {
            hash.len() == 12 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        });
        if other == own || !ours {
            continue;
        }
        let Ok(part) = DiskFile::open(&other) else { continue };
        if part.try_lock().is_err() {
            continue;
        }
        let _ = part::remove(&other);
        let _ = part.unlock();
    }
}

/// Waits, or ends early when `stop` is set.
fn wait(time: Duration, stop: &AtomicBool) -> Result<(), FetchError> {
    let until = Instant::now() + time;
    loop {
        if stop.load(Ordering::Acquire) {
            return Err(FetchError::Stopped);
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

/// Fetches one file, going on from its part. `reached`: the host was there for a file before.
fn download(
    hub: &Hub,
    dir: &Dir,
    source: &Source,
    file: &File,
    reached: bool,
    stop: &AtomicBool,
    say: Say<'_>,
) -> Result<(), FetchError> {
    let path = dir.path(source, file);
    let url = hub.url(source, file);
    make_parent(&path)?;
    drop_other_parts(dir, source, file);
    let Some(mut part) = Part::open(dir, source, file)? else { return Ok(()) };
    let have = part.cut_back(file.bytes)?;
    say(Progress::Begins { url: &url, path: &path, bytes: file.bytes, have });
    part.read(stop)?;

    let begun = Instant::now();
    let mut download = Download {
        hub,
        source,
        file,
        path: &path,
        url: &url,
        stop,
        begun,
        waited: Duration::ZERO,
        fetched: 0,
        reached: reached || (have > 0 && hub.pace().patient_with_a_part),
    };
    let mut begins_again = false;
    loop {
        if let Err(error) = download.rest(&mut part, say) {
            part.keep();
            return Err(error);
        }
        let found = part.sha256();
        if found == file.sha256 {
            break;
        }
        if begins_again {
            part.remove()?;
            return Err(FetchError::Checksum { url, found, wanted: file.sha256.to_owned() });
        }
        // A byte went wrong on the drive or on the way, which another try may not repeat.
        begins_again = true;
        part.empty()?;
        say(Progress::Again { url: &url, found: &found });
    }
    // A file that got the name while this came, placed by hand: it is checked as any other, and
    // never replaced.
    let taken = match dir.kept(source, file) {
        Kept::Missing => false,
        Kept::Ready => true,
        Kept::Unchecked => {
            if let Err(error) = check(dir, source, file, stop, say) {
                part.keep();
                return Err(error);
            }
            true
        }
    };
    if taken {
        part.remove()?;
        return Ok(());
    }
    part.name(dir, source, file)?;
    say(Progress::Done { path: &path, fetched: download.fetched, time: begun.elapsed() });
    Ok(())
}

/// A download that runs.
struct Download<'a> {
    hub: &'a Hub,
    source: &'a Source,
    file: &'a File,
    path: &'a Path,
    url: &'a str,
    stop: &'a AtomicBool,
    begun: Instant,
    /// Of the time since it began: waits after a failure.
    waited: Duration,
    /// The bytes that came.
    fetched: u64,
    /// Something of it is there, or came before: an outage is waited out.
    reached: bool,
}

/// How a range ended.
enum Ended {
    /// All of it came.
    Whole,
    /// It did not, and another try may bring it.
    Cut { why: String, after: Option<Duration> },
    /// The server has nothing at this offset.
    Range,
}

impl Download<'_> {
    /// The time it ran, without its waits.
    fn time(&self) -> Duration {
        self.begun.elapsed().saturating_sub(self.waited)
    }

    /// Ends a download with a limit ([`Pace::limit`](crate::client::Pace)) that would take longer:
    /// by its rate, once a twentieth of the limit says what that is.
    fn in_time(&self, part: &Part) -> Result<(), FetchError> {
        let Some(limit) = self.hub.pace().limit else { return Ok(()) };
        let ran = self.begun.elapsed();
        if ran < limit / 20 {
            return Ok(());
        }
        let left = self.file.bytes - part.have().min(self.file.bytes);
        let rate = self.fetched as f64 / ran.as_secs_f64().max(1e-3);
        if left == 0 || ran.as_secs_f64() + left as f64 / rate <= limit.as_secs_f64() {
            return Ok(());
        }
        let (url, left, rate) = (self.url.to_owned(), Bytes(left), Bytes(rate as u64));
        Err(FetchError::TooSlow { url, left, rate, limit })
    }

    /// How much the next range asks for.
    fn range(&self) -> u64 {
        let pace = self.hub.pace();
        if self.fetched == 0 {
            return pace.first;
        }
        let rate = self.fetched as f64 / self.time().as_secs_f64().max(1e-3);
        ((rate * pace.range_time.as_secs_f64()) as u64).clamp(pace.least, pace.most)
    }

    /// Fetches what is missing of the file into `part`.
    fn rest(&mut self, part: &mut Part, say: Say<'_>) -> Result<(), FetchError> {
        let pace = *self.hub.pace();
        // The failures since the last new byte, and when that came. A byte is new when the part was
        // never so long: a server without ranges that is cut again and again brings none.
        let mut failed = 0u32;
        let mut last = Instant::now();
        let mut longest = part.have();
        let mut began_again = false;
        while part.have() < self.file.bytes {
            let to = self.file.bytes.min(part.have().saturating_add(self.range()));
            let ended = self.one(part, to, say)?;
            if part.have() > longest {
                longest = part.have();
                (failed, last) = (0, Instant::now());
                self.reached = true;
            }
            let (why, after) = match ended {
                Ended::Whole => continue,
                Ended::Range if !began_again => {
                    began_again = true;
                    part.empty()?;
                    longest = 0;
                    continue;
                }
                Ended::Range => return Err(self.status(416)),
                Ended::Cut { why, after } => (why, after),
            };
            failed += 1;
            let left = pace.patience.saturating_sub(last.elapsed());
            let over = if self.reached { left.is_zero() } else { failed >= pace.tries };
            if over {
                return Err(self.no_network(why));
            }
            let pause = after.unwrap_or(pace.wait * (1 << (failed - 1).min(16)));
            let pause = pause.min(pace.longest_wait);
            let left = self.reached.then_some(left);
            let pause = pause.min(left.unwrap_or(pause));
            say(Progress::Waits { url: self.url, why: &why, wait: pause, left });
            // Whatever is waited for, what came before it is safe.
            part.sync()?;
            let waits = Instant::now();
            wait(pause, self.stop)?;
            self.waited += waits.elapsed();
        }
        Ok(())
    }

    /// Asks for the bytes up to `to` once, and writes what comes.
    fn one(&mut self, part: &mut Part, to: u64, say: Say<'_>) -> Result<Ended, FetchError> {
        let cut = |why: &str| Ok(Ended::Cut { why: why.to_owned(), after: None });
        let mut end = 0;
        if self.stop.load(Ordering::Acquire) {
            return Err(FetchError::Stopped);
        }
        let events = self.hub.ask(self.source, self.file, part.have(), to);
        loop {
            let event = events.recv_timeout(LOOK);
            if self.stop.load(Ordering::Acquire) {
                return Err(FetchError::Stopped);
            }
            match event {
                // What does not answer at all ends by the waits of its request.
                Err(RecvTimeoutError::Timeout) if self.fetched == 0 => {}
                Err(RecvTimeoutError::Timeout) => self.in_time(part)?,
                Err(RecvTimeoutError::Disconnected) => return cut("the request ended"),
                Ok(Event::Begins { from, end: behind }) => {
                    // A server without ranges sends all of it: it is taken from the start.
                    if from != part.have() {
                        part.empty()?;
                    }
                    end = behind;
                }
                Ok(Event::Bytes(bytes)) => {
                    part.write(&bytes)?;
                    self.fetched += bytes.len() as u64;
                    part.sync_sometimes(self.hub.pace())?;
                    say(Progress::Goes {
                        path: self.path,
                        bytes: self.file.bytes,
                        have: part.have(),
                        fetched: self.fetched,
                        time: self.time(),
                    });
                    self.in_time(part)?;
                }
                Ok(Event::Ends) if part.have() == end => return Ok(Ended::Whole),
                Ok(Event::Ends) => return cut("the connection ended early"),
                Ok(Event::Breaks(why)) => return cut(&why),
                Ok(Event::Refused(Refused::Passing { why, after })) => {
                    return Ok(Ended::Cut { why, after });
                }
                Ok(Event::Refused(Refused::Range)) => return Ok(Ended::Range),
                // What answers in place of the host during an outage (a portal that asks for a
                // password) has no certificate of it, and goes away.
                Ok(Event::Refused(Refused::Network(why))) if self.reached => return cut(&why),
                Ok(Event::Refused(Refused::Network(why))) => return Err(self.no_network(why)),
                Ok(Event::Refused(Refused::Status(status))) => return Err(self.status(status)),
                Ok(Event::Refused(Refused::Redirect(why))) => {
                    return Err(FetchError::Redirect { url: self.url.to_owned(), why });
                }
                Ok(Event::Refused(Refused::AnotherFile(why))) => {
                    return Err(FetchError::AnotherFile { url: self.url.to_owned(), why });
                }
            }
        }
    }

    fn no_network(&self, why: String) -> FetchError {
        FetchError::NoNetwork { url: self.url.to_owned(), path: self.path.to_owned(), why }
    }

    fn status(&self, status: u16) -> FetchError {
        FetchError::Status { url: self.url.to_owned(), path: self.path.to_owned(), status }
    }
}
