//! A download: what is there already, whether the rest fits, and the bytes that are missing.
//!
//! [`fetch`] takes a list of files of one repository and returns when every one of them is in the
//! models directory, checked. A file that is ready costs nothing; one without a marker is hashed; one
//! whose bytes are in the directory under another name is linked; what is left is fetched, range by
//! range into a `.part` that a later call continues.

use std::fs::{self, File as DiskFile, OpenOptions, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ares_core::units::Bytes;
use sha2::{Digest, Sha256};

use crate::client::{Hub, Refused};
use crate::dir::{self, Dir, Kept, SPARE};
use crate::table::{File, Source};

/// How many tries in a row may end without a byte.
const TRIES: u32 = 5;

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
        "{url} arrived with the sha256 {found}, and the table's is {wanted}: the download was \
         deleted, and nothing of it is used"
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
        "the download was stopped; what came of it is kept, and the next start goes on from it"
    )]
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
    /// `have` of the file's `bytes` are there, `fetched` of them in the `time` since it began.
    Goes { path: &'a Path, bytes: u64, have: u64, fetched: u64, time: Duration },
    /// A try failed, and another follows in `wait`.
    Waits { url: &'a str, why: &'a str, wait: Duration },
    /// The file is there and was checked.
    Done { path: &'a Path, fetched: u64, time: Duration },
}

/// What a fetch tells its caller, again and again while it runs.
pub type Say<'a> = &'a mut dyn FnMut(Progress<'_>);

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> FetchError + '_ {
    |source| FetchError::Io { path: path.to_owned(), source }
}

/// Brings `files` of `source` into `dir`, and returns their paths. `stop` ends it as soon as it is
/// set; what came of a file stays for the next call.
pub fn fetch(
    hub: &Hub,
    dir: &Dir,
    source: &Source,
    files: &[File],
    stop: &AtomicBool,
    say: Say<'_>,
) -> Result<Vec<PathBuf>, FetchError> {
    let mut missing = Vec::new();
    for file in files {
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
    for file in missing {
        download(hub, dir, source, file, stop, say)?;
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

/// A file that is there without its marker: the right sha256 gives it one.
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
    if found != file.sha256 {
        return Err(not_the_file(found));
    }
    dir.mark(source, file, &metadata).map_err(io_error(&path))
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
    dir.mark(source, file, &metadata).map_err(io_error(&path))?;
    say(Progress::Linked { path: &path, from: &from });
    Ok(true)
}

fn make_parent(path: &Path) -> Result<(), FetchError> {
    let parent = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(io_error(parent))
}

/// The part of a download, locked for this process. `None`: the file got its name meanwhile.
fn locked_part(
    dir: &Dir,
    source: &Source,
    file: &File,
) -> Result<Option<(DiskFile, PathBuf)>, FetchError> {
    let path = dir.part(source, file);
    let same = |part: &DiskFile| -> io::Result<bool> {
        let (open, named) = (part.metadata()?, fs::metadata(&path));
        Ok(named.is_ok_and(|named| named.ino() == open.ino() && named.dev() == open.dev()))
    };
    loop {
        let part = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(io_error(&path))?;
        match part.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(FetchError::Busy { path: dir.path(source, file) });
            }
            Err(TryLockError::Error(error)) => return Err(io_error(&path)(error)),
        }
        // Another process may have finished it between the opening and the lock, and given it its
        // name: what is open here is then the model file itself.
        if !same(&part).map_err(io_error(&path))? {
            continue;
        }
        if dir.kept(source, file) == Kept::Ready {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        return Ok(Some((part, path)));
    }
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
        if other != own
            && hash.is_some_and(|hash| {
                hash.len() == 12 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
            && DiskFile::open(&other).is_ok_and(|part| part.try_lock().is_ok())
        {
            let _ = fs::remove_file(&other);
        }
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

/// How a range ended.
enum Ended {
    /// All of it came.
    Whole,
    /// The connection did not bring the rest.
    Cut(String),
}

/// Fetches one file, going on from its part.
fn download(
    hub: &Hub,
    dir: &Dir,
    source: &Source,
    file: &File,
    stop: &AtomicBool,
    say: Say<'_>,
) -> Result<(), FetchError> {
    let path = dir.path(source, file);
    let url = hub.url(source, file);
    make_parent(&path)?;
    drop_other_parts(dir, source, file);
    let Some((mut part, part_path)) = locked_part(dir, source, file)? else {
        return Ok(());
    };
    let on_part = || io_error(&part_path);

    let mut have = part.metadata().map_err(on_part())?.len();
    if have > file.bytes {
        part.set_len(0).map_err(on_part())?;
        have = 0;
    }
    say(Progress::Begins { url: &url, path: &path, bytes: file.bytes, have });
    // What is there is hashed first; what comes is hashed as it comes.
    let mut hash = Sha256::new();
    part.seek(SeekFrom::Start(0)).map_err(on_part())?;
    dir::hash_rest(&mut part, &mut hash, stop).map_err(on_part())?.ok_or(FetchError::Stopped)?;

    let pace = hub.pace();
    let begun = Instant::now();
    let mut fetched = 0u64;
    let mut failed = 0u32;
    let mut began_again = false;
    let mut block = vec![0u8; 1 << 20];
    while have < file.bytes {
        if stop.load(Ordering::Acquire) {
            return Err(FetchError::Stopped);
        }
        let size = if fetched == 0 {
            pace.first
        } else {
            let rate = fetched as f64 / begun.elapsed().as_secs_f64().max(1e-3);
            ((rate * pace.range_time.as_secs_f64()) as u64).clamp(pace.least, pace.most)
        };
        let to = file.bytes.min(have.saturating_add(size));
        let before = have;
        let (why, after) = match hub.range(source, file, have, to) {
            Ok(mut answer) => {
                // A server without ranges sends all of it: it is taken from the start.
                if answer.from != have {
                    part.set_len(0).map_err(on_part())?;
                    part.seek(SeekFrom::Start(0)).map_err(on_part())?;
                    (hash, have) = (Sha256::new(), 0);
                }
                let ended = loop {
                    if stop.load(Ordering::Acquire) {
                        return Err(FetchError::Stopped);
                    }
                    match answer.body.read(&mut block) {
                        Ok(0) if have == answer.end => break Ended::Whole,
                        Ok(0) => break Ended::Cut("the connection ended early".to_owned()),
                        Ok(n) => {
                            part.write_all(&block[..n]).map_err(on_part())?;
                            hash.update(&block[..n]);
                            have += n as u64;
                            fetched += n as u64;
                            say(Progress::Goes {
                                path: &path,
                                bytes: file.bytes,
                                have,
                                fetched,
                                time: begun.elapsed(),
                            });
                            if have == answer.end {
                                break Ended::Whole;
                            }
                        }
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                        Err(error) => break Ended::Cut(error.to_string()),
                    }
                };
                match ended {
                    Ended::Whole => {
                        failed = 0;
                        continue;
                    }
                    Ended::Cut(why) => (why, None),
                }
            }
            Err(Refused::Passing { why, after }) => (why, after),
            Err(Refused::Range) if !began_again => {
                began_again = true;
                part.set_len(0).map_err(on_part())?;
                part.seek(SeekFrom::Start(0)).map_err(on_part())?;
                (hash, have) = (Sha256::new(), 0);
                continue;
            }
            Err(Refused::Range) => return Err(FetchError::Status { url, path, status: 416 }),
            Err(Refused::Network(why)) => return Err(FetchError::NoNetwork { url, path, why }),
            Err(Refused::Status(status)) => return Err(FetchError::Status { url, path, status }),
            Err(Refused::Redirect(why)) => return Err(FetchError::Redirect { url, why }),
            Err(Refused::AnotherFile(why)) => return Err(FetchError::AnotherFile { url, why }),
        };
        // A byte that came sets the count back.
        if have > before {
            failed = 0;
        }
        failed += 1;
        if failed == TRIES {
            return Err(FetchError::NoNetwork { url, path, why });
        }
        let pause = after.unwrap_or(pace.wait * (1 << (failed - 1)));
        say(Progress::Waits { url: &url, why: &why, wait: pause });
        wait(pause, stop)?;
    }

    let found = dir::hex(hash);
    if found != file.sha256 {
        fs::remove_file(&part_path).map_err(on_part())?;
        return Err(FetchError::Checksum { url, found, wanted: file.sha256.to_owned() });
    }
    part.sync_all().map_err(on_part())?;
    let metadata = part.metadata().map_err(on_part())?;
    fs::rename(&part_path, &path).map_err(io_error(&path))?;
    dir::sync_parent(&path).map_err(io_error(&path))?;
    dir.mark(source, file, &metadata).map_err(io_error(&path))?;
    say(Progress::Done { path: &path, fetched, time: begun.elapsed() });
    Ok(())
}
