//! A copy of a part of a model that Ares makes itself on another drive: the file, the record of
//! what is in it, and when a read may use it.
//!
//! The file keeps the model's offsets and is sparse: it holds the experts and the n-gram table and
//! is empty elsewhere. It is made in pieces of [`PIECE`] bytes on a fixed grid, and a read may use
//! it where every piece it touches is ready. Beside it lies the record: of which file of a model it
//! is (path, size, time of change, a sum of the GGUF header), which pieces were written, each with
//! a checksum, and the times of the copy itself when it was last left.
//!
//! A piece is ready once it was read back from the drive and its sum was right. At the next load the
//! pieces of the record are ready at once if the copy still has the times of the record: nobody
//! wrote to it since. Otherwise (the server was killed, or something else wrote there) each is read
//! and compared first ([`Copier`](crate::Copier)). A file of the model that changed makes the copy
//! void: by its size, its time or its header, or by some pieces of it that are compared with the
//! record at every load.

use std::ffi::CString;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use ares_core::checksum::checksum;
use ares_gguf::Gguf;

use crate::buffer::Buffer;
use crate::file::{self, DriveInfo};

/// The bytes of a piece: what is written, compared and counted as a whole. Small beside an expert,
/// large beside a read of a drive, and 8 bytes of checksum for each.
pub(crate) const PIECE: u64 = 256 << 10;
/// What offsets, lengths and addresses of direct reads and writes are multiples of.
pub(crate) const BLOCK: usize = 4096;

/// What a copy is called: the name of the part, and this.
const COPY: &str = ".ares-copy";
/// What its record is called: the name of the copy, and this.
const RECORD: &str = ".record";
const MAGIC: &[u8; 16] = b"ares model copy\x01";
/// How long a load waits at most for another server to let go of copies, all of them together.
pub(crate) const LOCK_WAIT: Duration = Duration::from_secs(5);
/// The pieces a load compares with the model before it believes a record.
const SAMPLES: usize = 64;

/// The copies this process has open. A load of a model that was unloaded a moment ago takes the copy
/// over from the thread that still waits for its drive ([`OwnCopy::take_turn`]).
static OPEN: Mutex<Vec<Weak<OwnCopy>>> = Mutex::new(Vec::new());

/// The piece is no part of what is copied.
const UNUSED: u8 = 0;
/// It is to be copied.
const MISSING: u8 = 1;
/// The record has it, and its sum is not compared yet.
const RECORDED: u8 = 2;
/// Reads may use it.
const READY: u8 = 3;

/// The sum of a piece or a header.
pub(crate) fn sum(bytes: &[u8]) -> u64 {
    checksum([bytes].into_iter())
}

/// A time of change of a file, as (seconds, nanoseconds).
type Time = (i64, i64);

/// What a copy was made of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Source {
    path: PathBuf,
    size: u64,
    changed: Time,
    header: u64,
}

impl Source {
    /// Part `part` of `gguf` as it is now.
    fn of(gguf: &Gguf, part: u16) -> io::Result<Self> {
        // Where it lies, whatever links lead there: a link that is switched between two models of one
        // file name must not make each void the other's copy.
        let path = gguf.path(part).canonicalize()?;
        let file = File::open(&path)?;
        let meta = file.metadata()?;
        // The header is everything before the part's first tensor.
        let first = gguf.tensors().iter().filter(|t| t.part == part).map(|t| t.offset).min();
        let mut header = vec![0u8; first.unwrap_or(0).min(meta.len()) as usize];
        file.read_exact_at(&mut header, 0)?;
        let changed = (meta.mtime(), meta.mtime_nsec());
        Ok(Self { path, size: meta.len(), changed, header: sum(&header) })
    }

    /// Whether `self` and `other` have the same bytes, as far as this says; where they lie does
    /// not count.
    fn same_bytes(&self, other: &Self) -> bool {
        (self.size, self.changed, self.header) == (other.size, other.changed, other.header)
    }

    /// What makes the model's file `now` another than this one.
    fn differs_by(&self, now: &Self) -> &'static str {
        match () {
            () if self.size != now.size => "the model's file has another size",
            () if self.header != now.header => "the model's file has another header",
            () => "the model's file has another time of change",
        }
    }

    /// Whether the file behind `meta` still has the size and the time it had.
    fn is_still(&self, meta: &std::fs::Metadata) -> bool {
        (meta.len(), (meta.mtime(), meta.mtime_nsec())) == (self.size, self.changed)
    }
}

impl Source {
    /// Whether the file has the bytes of `pieces`, as far as some of them spread over it say: size,
    /// time and header do not prove it. A piece that cannot be read says nothing: a copy is wanted
    /// most where the model's own drive fails. Only where none can be read it is an error.
    fn has(&self, pieces: &[(u32, u64)]) -> Result<bool, String> {
        let text =
            |e: io::Error| format!("the model's file {} cannot be read: {e}", self.path.display());
        let file = Opened::new(&self.path, false).map_err(text)?;
        file.write_back().map_err(text)?;
        let mut failed = None;
        let mut compared = pieces.is_empty();
        let mut buffer = Buffer::aligned(PIECE as usize, BLOCK);
        let picked =
            (0..SAMPLES.min(pieces.len())).map(|n| n * pieces.len() / SAMPLES.min(pieces.len()));
        for (piece, want) in picked.map(|at| pieces[at]) {
            if u64::from(piece) * PIECE >= self.size {
                return Ok(false);
            }
            let into = &mut buffer.as_mut_slice()[..piece_len(self.size, piece as usize)];
            match self.sample(&file, into, piece) {
                Ok(()) if sum(into) != want => return Ok(false),
                Ok(()) => compared = true,
                Err(e) => failed = Some(e),
            }
        }
        match failed {
            Some(e) if !compared => Err(text(e)),
            _ => Ok(true),
        }
    }

    fn sample(&self, file: &Opened, into: &mut [u8], piece: u32) -> io::Result<()> {
        #[cfg(test)]
        if faults::UNREADABLE.get().contains(&piece) {
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }
        file.read(into, u64::from(piece) * PIECE)
    }
}

/// The size and times of a copy when its writer left it: (size, written, changed).
type Stamp = (u64, Time, Time);

fn stamp(file: &File) -> io::Result<Stamp> {
    let meta = file.metadata()?;
    Ok((meta.len(), (meta.mtime(), meta.mtime_nsec()), (meta.ctime(), meta.ctime_nsec())))
}

/// The record of a copy.
#[derive(Debug, PartialEq, Eq)]
struct Record {
    source: Source,
    /// The copy as it was left, `None` while pieces of it are not compared yet.
    left: Option<Stamp>,
    /// The pieces that were written, each with its sum.
    pieces: Vec<(u32, u64)>,
}

/// What lies where a record is looked for.
enum Found {
    Nothing,
    /// A record of ours that cannot be read any more.
    Damaged,
    Record(Record),
    /// Something else.
    Foreign,
}

impl Record {
    /// The bytes of the pieces it has.
    fn bytes(&self) -> u64 {
        let pieces = self.pieces.iter().map(|(piece, _)| u64::from(*piece));
        pieces.map(|piece| self.source.size.saturating_sub(piece * PIECE).min(PIECE)).sum()
    }

    fn encode(&self) -> Vec<u8> {
        let path = self.source.path.as_os_str().as_bytes();
        let mut out = Vec::with_capacity(160 + path.len() + 12 * self.pieces.len());
        out.extend_from_slice(MAGIC);
        let mut word = |n: u64| out.extend_from_slice(&n.to_le_bytes());
        word(PIECE);
        word(self.source.size);
        word(self.source.changed.0 as u64);
        word(self.source.changed.1 as u64);
        word(self.source.header);
        let (size, written, changed) = self.left.unwrap_or_default();
        word(u64::from(self.left.is_some()));
        for n in [size, written.0 as u64, written.1 as u64, changed.0 as u64, changed.1 as u64] {
            word(n);
        }
        word(path.len() as u64);
        word(self.pieces.len() as u64);
        out.extend_from_slice(path);
        for (piece, sum) in &self.pieces {
            out.extend_from_slice(&piece.to_le_bytes());
            out.extend_from_slice(&sum.to_le_bytes());
        }
        let all = sum(&out);
        out.extend_from_slice(&all.to_le_bytes());
        out
    }

    fn read(path: &Path) -> io::Result<Found> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Found::Nothing),
            Err(e) => return Err(e),
        };
        match bytes.strip_prefix(&MAGIC[..]) {
            Some(rest) => Ok(Self::decode(&bytes, rest).map_or(Found::Damaged, Found::Record)),
            None => Ok(Found::Foreign),
        }
    }

    /// The record in `all`, which is the magic and `rest`; `None` where it is not whole.
    fn decode(all: &[u8], mut rest: &[u8]) -> Option<Self> {
        let (body, last) = all.split_at_checked(all.len().checked_sub(8)?)?;
        if sum(body).to_le_bytes() != *last {
            return None;
        }
        let word = |rest: &mut &[u8]| {
            let (word, after) = rest.split_first_chunk::<8>()?;
            *rest = after;
            Some(u64::from_le_bytes(*word))
        };
        let mut words = [0u64; 13];
        for n in &mut words {
            *n = word(&mut rest)?;
        }
        let [piece, size, at, at_ns, header, left, left_size, w, w_ns, c, c_ns, n_path, n_pieces] =
            words;
        if piece != PIECE {
            return None;
        }
        let (path, mut rest) = rest.split_at_checked(usize::try_from(n_path).ok()?)?;
        let mut pieces = Vec::new();
        for _ in 0..n_pieces {
            let (piece, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            pieces.push((u32::from_le_bytes(*piece), word(&mut rest)?));
        }
        Some(Self {
            source: Source {
                path: PathBuf::from(std::ffi::OsString::from_vec(path.to_vec())),
                size,
                changed: (at as i64, at_ns as i64),
                header,
            },
            left: (left != 0).then_some((
                left_size,
                (w as i64, w_ns as i64),
                (c as i64, c_ns as i64),
            )),
            pieces,
        })
    }
}

/// A file opened for the page cache and, where the filesystem has it, for direct I/O.
#[derive(Debug)]
pub(crate) struct Opened {
    buffered: File,
    direct: Option<File>,
}

impl Opened {
    pub(crate) fn new(path: &Path, write: bool) -> io::Result<Self> {
        let open = |flags: i32| {
            let mut options = OpenOptions::new();
            options
                .read(true)
                .write(write)
                .custom_flags(flags | if write { libc::O_NOFOLLOW } else { 0 });
            options.open(path)
        };
        Ok(Self { buffered: open(0)?, direct: open(libc::O_DIRECT).ok() })
    }

    /// The file for a transfer of `len` bytes: direct I/O takes whole blocks only, so the end of a
    /// file goes through the page cache.
    fn way(&self, len: usize) -> &File {
        self.direct.as_ref().filter(|_| len.is_multiple_of(BLOCK)).unwrap_or(&self.buffered)
    }

    /// Reads from the drive, also where the bytes lie in the page cache. What was written must be
    /// synced before.
    pub(crate) fn read(&self, into: &mut [u8], offset: u64) -> io::Result<()> {
        let file = self.way(into.len());
        if std::ptr::eq(file, &self.buffered) {
            self.forget(offset, into.len());
        }
        let done = match file.read_exact_at(into, offset) {
            // A filesystem may open a file for direct I/O and refuse the read.
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
                self.forget(offset, into.len());
                self.buffered.read_exact_at(into, offset)
            }
            done => done,
        };
        if self.direct.is_none() {
            self.forget(offset, into.len());
        }
        done
    }

    pub(crate) fn write(&self, bytes: &[u8], offset: u64) -> io::Result<()> {
        match self.way(bytes.len()).write_all_at(bytes, offset) {
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
                self.buffered.write_all_at(bytes, offset)
            }
            done => done,
        }
    }

    /// As before any direct read of a file that is not ours: [`file::write_back`].
    pub(crate) fn write_back(&self) -> io::Result<()> {
        file::write_back(&self.buffered)
    }

    pub(crate) fn sync(&self) -> io::Result<()> {
        self.buffered.sync_data()
    }

    pub(crate) fn metadata(&self) -> io::Result<std::fs::Metadata> {
        self.buffered.metadata()
    }

    /// Takes a range out of the page cache.
    fn forget(&self, offset: u64, len: usize) {
        // SAFETY: a call on an open descriptor with plain integers; a refusal changes nothing.
        unsafe {
            libc::posix_fadvise(
                self.buffered.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
}

/// One file that Ares made on another drive as the copy of one part of a model.
#[derive(Debug)]
pub struct OwnCopy {
    path: PathBuf,
    record: PathBuf,
    drive: DriveInfo,
    source: Source,
    /// The copy, whose lock this holds: one server at a time reads and writes it.
    pub(crate) file: Opened,
    pieces: Box<[AtomicU8]>,
    sums: Mutex<Vec<u64>>,
    /// Held while the record is written, which takes as long as the drive does. Not `sums`, which a
    /// load takes.
    saving: Mutex<()>,
    /// The bytes of all pieces that are or are to be copied, and of those that are ready.
    wanted: u64,
    ready: AtomicU64,
    /// It is being written to: no read uses it meanwhile ([`OwnCopy::set_writing`]).
    writing: AtomicBool,
    /// It failed: no read uses it and nothing more is copied.
    gone: AtomicBool,
    /// A copier has its turn ([`OwnCopy::take_turn`]).
    taken: AtomicBool,
    /// What the copy held before and why it was thrown away at this load.
    voided: Mutex<Option<(u64, String)>>,
    /// The record says that a read failed: the next load compares the copy.
    noted: AtomicBool,
    #[cfg(test)]
    pub(crate) slow_save: Mutex<Duration>,
    /// Who may read and write the copy and its record: who may read the model, and we.
    mode: u32,
}

/// The turn of one copier at a copy: one thread at a time writes it.
#[derive(Debug)]
pub(crate) struct Turn(Arc<OwnCopy>);

impl Drop for Turn {
    fn drop(&mut self) {
        self.0.taken.store(false, Ordering::Release);
    }
}

impl OwnCopy {
    /// Opens the copy of part `part` of `gguf` in the directory `dir`, or makes an empty one, for
    /// the byte ranges `wanted` of the part. Nothing is copied here, and only some pieces are read
    /// of the model, to see that the record is of its bytes. Another server that has the copy is
    /// waited for until `deadline`.
    ///
    /// # Errors
    ///
    /// Why the directory cannot be used: what Ares did not make is never touched.
    pub(crate) fn open(
        gguf: &Gguf,
        part: u16,
        dir: &Path,
        wanted: &[std::ops::Range<u64>],
        deadline: Instant,
    ) -> Result<Arc<Self>, String> {
        let text = |e: io::Error| e.to_string();
        let source = Source::of(gguf, part).map_err(text)?;
        let drive = file::disk_of(dir).map_err(|e| e.to_string())?.info();
        let mode = gguf.path(part).metadata().map_err(text)?.permissions().mode() & 0o666 | 0o600;
        let name = gguf.path(part).file_name().unwrap_or_default();
        let dir = &dir.canonicalize().map_err(text)?;
        let with = |name: &std::ffi::OsStr, more: &str| {
            let mut name = name.to_owned();
            name.push(more);
            name
        };
        let path = dir.join(with(name, COPY));
        let record = dir.join(with(path.file_name().unwrap_or_default(), RECORD));

        let n = source.size.div_ceil(PIECE) as usize;
        let mut pieces = vec![UNUSED; n];
        for range in wanted {
            let end = range.end.min(source.size);
            if range.start < end {
                pieces[(range.start / PIECE) as usize..=((end - 1) / PIECE) as usize].fill(MISSING);
            }
        }
        if let Some(copy) = open_here(&path) {
            // This process holds its lock: to wait for that would be to wait for itself.
            if let Some(why) = copy.refuses(&source, &pieces) {
                return Err(why);
            }
            return match source.has(&copy.in_state(|state| state == READY))? {
                true => Ok(copy),
                false => Err("the model's file changed while another load uses the copy".into()),
            };
        }

        // An empty file is one whose maker was stopped before it wrote its record.
        let found = Record::read(&record).map_err(text)?;
        let there = match path.symlink_metadata() {
            Ok(meta) => Some(meta),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        let empty = there.as_ref().is_none_or(|meta| meta.is_file() && meta.len() == 0);
        match &found {
            Found::Foreign => return Err(format!("{} is not a record of Ares", record.display())),
            Found::Nothing if !empty => {
                return Err(format!(
                    "{} is there without its record: Ares did not make it, or the record was \
                     removed; remove the file if it is not needed",
                    path.display()
                ));
            }
            // Before the lock, which a server that has that model loaded keeps.
            Found::Record(found) if of_another_model(&found.source, &source) => {
                return Err(another_model(&path, &found.source));
            }
            _ => {}
        }
        if there.is_none() {
            let mut options = OpenOptions::new();
            options.write(true).create_new(true).custom_flags(libc::O_NOFOLLOW).mode(mode);
            options.open(&path).map_err(text)?;
        }
        let file = Opened::new(&path, true).map_err(text)?;
        lock(&file.buffered, deadline)?;
        // Again, now that no other server writes it.
        let whole = file.metadata().map_err(text)?.len() == source.size;
        let mut voided = None;
        let keep = match Record::read(&record).map_err(text)? {
            Found::Record(found) if found.source.same_bytes(&source) => {
                let why = match source.has(&found.pieces)? {
                    _ if !whole => Some("the copy itself was cut"),
                    true => None,
                    false => Some("the model's file has other bytes"),
                };
                match why {
                    None => Some(found),
                    Some(why) => {
                        voided = Some((found.bytes(), why.to_owned()));
                        None
                    }
                }
            }
            Found::Record(found) if of_another_model(&found.source, &source) => {
                return Err(another_model(&path, &found.source));
            }
            Found::Record(found) => {
                let why = found.source.differs_by(&source);
                voided = Some((found.bytes(), why.to_owned()));
                None
            }
            _ => {
                let held = file.metadata().map_err(text)?.blocks() * 512;
                voided = Some((held, "its record cannot be read".to_owned()));
                None
            }
        };
        let mut sums = vec![0; n];
        if let Some(keep) = &keep {
            let untouched = keep.left == Some(stamp(&file.buffered).map_err(text)?);
            for (piece, sum) in &keep.pieces {
                let Some(state) = pieces.get_mut(*piece as usize) else { continue };
                *state = if untouched { READY } else { RECORDED };
                sums[*piece as usize] = *sum;
            }
        }
        let bytes_in = |state: fn(u8) -> bool| -> u64 {
            let all = pieces.iter().enumerate().filter(|(_, s)| state(**s));
            all.map(|(i, _)| piece_len(source.size, i) as u64).sum()
        };
        let copy = Self {
            path,
            record,
            drive,
            wanted: bytes_in(|s| s != UNUSED),
            ready: AtomicU64::new(bytes_in(|s| s == READY)),
            source,
            file,
            pieces: pieces.into_iter().map(AtomicU8::new).collect(),
            sums: Mutex::new(sums),
            saving: Mutex::new(()),
            writing: AtomicBool::new(false),
            gone: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            voided: Mutex::new(voided.filter(|(bytes, _)| *bytes > 0)),
            noted: AtomicBool::new(false),
            #[cfg(test)]
            slow_save: Mutex::default(),
            mode,
        };
        if keep.is_none() {
            // The record first: from here on the file is known as ours and as empty.
            copy.save().map_err(text)?;
            let started = copy.start_empty();
            if !matches!(started, Ok(true)) {
                let _ = std::fs::remove_file(&copy.path);
                let _ = std::fs::remove_file(&copy.record);
                started.map_err(text)?;
                return Err(
                    "its filesystem does not take a sparse file of the model's size (exFAT \
                            and FAT have none): the copy would take the room of the whole model; \
                            name a directory on another filesystem, or copy the model's files \
                            there yourself"
                        .into(),
                );
            }
        }
        let copy = Arc::new(copy);
        OPEN.lock().unwrap_or_else(PoisonError::into_inner).push(Arc::downgrade(&copy));
        Ok(copy)
    }

    /// Why the copy, which this process has open, does not serve a load of `source` that wants
    /// `pieces`; `None` where it does.
    fn refuses(&self, source: &Source, pieces: &[u8]) -> Option<String> {
        let mut wanted = pieces.iter().enumerate().filter(|(_, state)| **state != UNUSED);
        if self.source.path != source.path {
            Some(another_model(&self.path, &self.source))
        } else if self.source != *source {
            Some("the model's file changed while another load of this server uses its copy".into())
        } else if self.is_gone() {
            Some("a read of the copy failed, and a load of this server still has it open".into())
        } else if wanted.any(|(piece, _)| self.state(piece) == UNUSED) {
            Some("another load of this server has the copy open for other tensors".into())
        } else {
            None
        }
    }

    /// The pieces in a state for which `take` holds, each with its sum. The state is read first: a
    /// piece has its sum before it is ready.
    fn in_state(&self, take: impl Fn(u8) -> bool) -> Vec<(u32, u64)> {
        let state = |piece: &usize| take(self.pieces[*piece].load(Ordering::Acquire));
        let pieces: Vec<usize> = (0..self.pieces.len()).filter(state).collect();
        let sums = self.sums.lock().unwrap_or_else(PoisonError::into_inner);
        pieces.into_iter().map(|piece| (piece as u32, sums[piece])).collect()
    }

    /// The turn to write the copy, if no other copier has it: one that was left behind at an unload
    /// has it until its drive has answered.
    pub(crate) fn take_turn(self: &Arc<Self>) -> Option<Turn> {
        let taken = self.taken.swap(true, Ordering::Acquire);
        (!taken).then(|| Turn(Arc::clone(self)))
    }

    /// The bytes that the copy held and that were thrown away as it was opened, and why: once.
    pub fn take_voided(&self) -> Option<(u64, String)> {
        self.voided.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    /// Waits until the room of what was deleted or thrown away is back: btrfs gives it with its next
    /// commit. This can take seconds and is not for a load.
    pub(crate) fn settle(&self) {
        // SAFETY: a call on an open descriptor.
        unsafe { libc::syncfs(self.file.buffered.as_raw_fd()) };
    }

    /// Empties the file and gives it the size of the model's. False where the filesystem took the
    /// room of that size at once: the file is empty then.
    fn start_empty(&self) -> io::Result<bool> {
        let file = &self.file.buffered;
        file.set_len(0)?;
        // Without copy on write btrfs neither compresses the file (it would read it through the
        // page cache) nor keeps sums of its own. Other filesystems do not know the flag.
        no_cow(file);
        if let Err(e) = set_len(file, self.source.size) {
            file.set_len(0)?;
            // A file of holes takes no room, so this filesystem would fill them.
            return match e.raw_os_error() {
                Some(libc::ENOSPC | libc::EFBIG) => Ok(false),
                _ => Err(e),
            };
        }
        let sparse = file.metadata()?.blocks() * 512 <= self.source.size / 2;
        if !sparse {
            file.set_len(0)?;
        }
        Ok(sparse)
    }

    /// The copy's file, and the drive it is on.
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn drive(&self) -> &DriveInfo {
        &self.drive
    }

    /// The file of the model it is a copy of.
    pub fn source(&self) -> &Path {
        &self.source.path
    }

    /// The bytes it is to hold, and those of them that reads may use now.
    pub fn wanted(&self) -> u64 {
        self.wanted
    }

    pub fn ready(&self) -> u64 {
        match self.is_gone() {
            true => 0,
            false => self.ready.load(Ordering::Relaxed),
        }
    }

    /// Whether everything it is to hold is ready.
    pub fn is_complete(&self) -> bool {
        self.ready() == self.wanted
    }

    /// The longest stretch of the file that is ready, where a test of the drive may read.
    pub fn longest_ready(&self) -> std::ops::Range<u64> {
        let (mut best, mut from) = (0..0, 0);
        for at in 0..=self.pieces.len() {
            if at < self.pieces.len() && self.state(at) == READY {
                continue;
            }
            if at - from > best.len() {
                best = from..at;
            }
            from = at + 1;
        }
        best.start as u64 * PIECE..(best.end as u64 * PIECE).min(self.source.size)
    }

    /// Whether a read of `len` bytes at `offset` may use the copy.
    pub(crate) fn covers(&self, offset: u64, len: usize) -> bool {
        // A read widened to blocks may run past the end of the file.
        let end = (offset + len.max(1) as u64).min(self.source.size);
        if self.is_gone() || self.writing.load(Ordering::Relaxed) || offset >= end {
            return false;
        }
        let mut pieces = (offset / PIECE) as usize..=((end - 1) / PIECE) as usize;
        pieces.all(|piece| self.pieces[piece].load(Ordering::Acquire) == READY)
    }

    /// Whether the copy is being written to. Many drives let a read wait for what they write, for a
    /// tenth of a second and more, and every step would wait with it: the reads go where the model
    /// is meanwhile.
    pub(crate) fn set_writing(&self, writing: bool) {
        self.writing.store(writing, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn is_written(&self) -> bool {
        self.writing.load(Ordering::Relaxed)
    }

    /// No read uses the copy from now on, and nothing more is copied to it: a read of it failed.
    pub(crate) fn give_up(&self) {
        self.gone.store(true, Ordering::Release);
    }

    /// Whether a read of it failed, so that it is left out.
    pub fn is_gone(&self) -> bool {
        self.gone.load(Ordering::Acquire)
    }

    fn state(&self, piece: usize) -> u8 {
        self.pieces[piece].load(Ordering::Relaxed)
    }

    pub(crate) fn n_pieces(&self) -> usize {
        self.pieces.len()
    }

    pub(crate) fn is_missing(&self, piece: usize) -> bool {
        self.state(piece) == MISSING
    }

    pub(crate) fn is_recorded(&self, piece: usize) -> bool {
        self.state(piece) == RECORDED
    }

    pub(crate) fn piece_len(&self, piece: usize) -> usize {
        piece_len(self.source.size, piece)
    }

    /// The sum the record has for `piece`.
    pub(crate) fn sum_of(&self, piece: usize) -> u64 {
        self.sums.lock().unwrap_or_else(PoisonError::into_inner)[piece]
    }

    /// `piece` is on the drive with the sum `sum`: reads may use it.
    pub(crate) fn set_ready(&self, piece: usize, sum: u64) {
        self.sums.lock().unwrap_or_else(PoisonError::into_inner)[piece] = sum;
        if self.pieces[piece].swap(READY, Ordering::Release) != READY {
            self.ready.fetch_add(self.piece_len(piece) as u64, Ordering::Relaxed);
        }
    }

    /// `piece` of the record is not what the record says: it is to be copied again.
    pub(crate) fn set_missing(&self, piece: usize) {
        self.pieces[piece].store(MISSING, Ordering::Relaxed);
    }

    /// Whether the model's file, open as `file`, is still the one this is a copy of.
    pub(crate) fn is_of(&self, file: &Opened) -> bool {
        file.metadata().is_ok_and(|meta| self.source.is_still(&meta))
    }

    /// Writes the record: the pieces that are on the drive now. What was written to the copy must
    /// be synced before, and nothing may write to it meanwhile.
    pub fn save(&self) -> io::Result<()> {
        let _saving = self.saving.lock().unwrap_or_else(PoisonError::into_inner);
        #[cfg(test)]
        {
            let slow = *self.slow_save.lock().unwrap();
            std::thread::sleep(slow);
        }
        let pieces = self.in_state(|state| matches!(state, RECORDED | READY));
        // The times vouch for every piece of the record, so only when each was compared.
        // Nor for a copy of which a read failed: the next load compares it and writes the piece that
        // cannot be read once more.
        let compared = (0..self.pieces.len()).all(|piece| self.state(piece) != RECORDED);
        let gone = self.is_gone();
        let left = if compared && !gone { Some(stamp(&self.file.buffered)?) } else { None };
        let bytes = Record { source: self.source.clone(), left, pieces }.encode();
        let mut new = self.record.clone().into_os_string();
        new.push(".new");
        let new = PathBuf::from(new);
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(true);
        options.custom_flags(libc::O_NOFOLLOW).mode(self.mode);
        let mut file = options.open(&new)?;
        file.write_all(&bytes)?;
        file.sync_data()?;
        std::fs::rename(&new, &self.record)?;
        File::open(self.record.parent().unwrap_or(Path::new(".")))?.sync_all()?;
        self.noted.fetch_or(gone, Ordering::Relaxed);
        Ok(())
    }

    /// Whether a read of it failed and its record does not say so yet.
    pub(crate) fn is_to_be_noted(&self) -> bool {
        self.is_gone() && !self.noted.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn is_saving(&self) -> bool {
        self.saving.try_lock().is_err()
    }

    /// The bytes free for this process on the copy's filesystem, and its size.
    pub(crate) fn room(&self) -> Option<(u64, u64)> {
        let dir = CString::new(self.path.parent()?.as_os_str().as_bytes()).ok()?;
        let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: the path ends with a NUL byte, and the call fills `stat` when it returns 0.
        let stat = unsafe {
            if libc::statvfs(dir.as_ptr(), stat.as_mut_ptr()) != 0 {
                return None;
            }
            stat.assume_init()
        };
        let of = |blocks: u64| blocks.saturating_mul(stat.f_frsize);
        Some((of(stat.f_bavail), of(stat.f_blocks)))
    }
}

/// The bytes of `piece` of a file of `size` bytes.
fn piece_len(size: u64, piece: usize) -> usize {
    PIECE.min(size - piece as u64 * PIECE) as usize
}

/// Whether `recorded` is another file than `now` that is still there as it was copied.
fn of_another_model(recorded: &Source, now: &Source) -> bool {
    recorded.path != now.path && recorded.path.metadata().is_ok_and(|meta| recorded.is_still(&meta))
}

/// That the copy `path` is of the model `recorded`.
fn another_model(path: &Path, recorded: &Source) -> String {
    format!(
        "{} is the copy of {}, a model of the same file name: name another directory",
        path.display(),
        recorded.path.display()
    )
}

/// The copy `path` if this process has it open.
fn open_here(path: &Path) -> Option<Arc<OwnCopy>> {
    let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
    open.retain(|copy| copy.strong_count() > 0);
    open.iter().filter_map(Weak::upgrade).find(|copy| copy.path == path)
}

/// Gives `file` the size `size`. A test may have it take the room at once, as exFAT does.
fn set_len(file: &File, size: u64) -> io::Result<()> {
    #[cfg(test)]
    match faults::NO_HOLES.get() {
        // SAFETY: a call on an open descriptor with plain integers.
        Some(0) => match unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, size as libc::off_t) }
        {
            0 => return Ok(()),
            errno => return Err(io::Error::from_raw_os_error(errno)),
        },
        Some(errno) => return Err(io::Error::from_raw_os_error(errno)),
        None => {}
    }
    file.set_len(size)
}

/// Takes the lock of a copy, by `deadline` at the latest.
fn lock(file: &File, deadline: Instant) -> Result<(), String> {
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(TryLockError::WouldBlock) => {
                return Err("another server uses the copy there".into());
            }
            Err(TryLockError::Error(e)) => return Err(format!("the copy cannot be locked: {e}")),
        }
    }
}

/// Turns copy on write off for `file`, which is empty, where the filesystem has it.
fn no_cow(file: &File) {
    /// `FS_NOCOW_FL` of `linux/fs.h`.
    const NO_COW: libc::c_int = 0x0080_0000;
    let mut flags: libc::c_int = 0;
    // SAFETY: the calls read and write one `int`, which outlives them.
    unsafe {
        if libc::ioctl(file.as_raw_fd(), libc::FS_IOC_GETFLAGS, &mut flags) == 0 {
            flags |= NO_COW;
            libc::ioctl(file.as_raw_fd(), libc::FS_IOC_SETFLAGS, &flags);
        }
    }
}

/// What goes wrong in the opens of this thread's test.
#[cfg(test)]
pub(crate) mod faults {
    use std::cell::Cell;

    thread_local! {
        /// The filesystem has no sparse files: a file takes its room at once (0), or has none for it
        /// (the error).
        pub(crate) static NO_HOLES: Cell<Option<i32>> = const { Cell::new(None) };
        /// The pieces of the model that cannot be read.
        pub(crate) static UNREADABLE: Cell<&'static [u32]> = const { Cell::new(&[]) };
    }
}
