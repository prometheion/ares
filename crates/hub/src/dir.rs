//! The models directory: where what Ares fetched is kept, and what tells a file that was checked
//! from one that was not.
//!
//! A file is kept under its repository's name and its path there. Beside it stands a marker,
//! `<file>.sha256`: the sha256 of the file's bytes, its size and its time of change. A file whose
//! marker says the table's sha256 (or an older one the table takes too, `File::older`) and the
//! file's own size and time is used without being read. A file without such a marker (put there
//! by hand, or changed) is hashed once. A download is
//! `<file>.<12 digits of its sha256>.part` until all of it was checked, with the length that is known to
//! be on the drive in `<part>.synced`.

use std::fs::{self, File as DiskFile, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

use crate::table::{File, Named, Quant, Source};

/// Bytes that stay free beside what is fetched.
pub const SPARE: u64 = 1 << 30;

/// The models directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dir {
    root: PathBuf,
    /// What a test says is free.
    free: Option<u64>,
}

/// What the directory holds of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kept {
    /// The table's file, or one of its older ones ([`File::older`]), checked.
    Ready,
    /// A file of that name that was not checked, or was changed since.
    Unchecked,
    /// No file of that name.
    Missing,
}

/// What a marker says.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Marker {
    sha256: String,
    bytes: u64,
    /// The file's time of change, in nanoseconds.
    changed: i128,
}

impl Marker {
    fn text(&self) -> String {
        format!("{} {} {}\n", self.sha256, self.bytes, self.changed)
    }

    fn read(path: &Path) -> Option<Self> {
        let text = fs::read_to_string(path).ok()?;
        let mut words = text.split_whitespace();
        Some(Self {
            sha256: words.next()?.to_owned(),
            bytes: words.next()?.parse().ok()?,
            changed: words.next()?.parse().ok()?,
        })
    }
}

fn changed(metadata: &Metadata) -> i128 {
    i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec())
}

/// `path` with `.ending` behind its name.
pub(crate) fn beside(path: &Path, ending: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".");
    name.push(ending);
    path.with_file_name(name)
}

/// Writes the entries of the directory `path` is in to the disk: a rename in it then holds over a
/// loss of power.
pub(crate) fn sync_parent(path: &Path) -> io::Result<()> {
    match path.parent() {
        Some(parent) => DiskFile::open(parent)?.sync_all(),
        None => Ok(()),
    }
}

impl Dir {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), free: None }
    }

    /// The directory with `free` bytes free, whatever its drive has: for tests.
    pub fn with_free(root: impl Into<PathBuf>, free: u64) -> Self {
        Self { root: root.into(), free: Some(free) }
    }

    /// Where models by name are kept when `--models-dir` names no directory: `ares/models` under
    /// `data_home` (`XDG_DATA_HOME`, an absolute path only), else under `.local/share` of `home`.
    pub fn default_root(data_home: Option<PathBuf>, home: Option<PathBuf>) -> Option<PathBuf> {
        data_home
            .filter(|path| path.is_absolute())
            .or_else(|| Some(home.filter(|home| home.is_absolute())?.join(".local/share")))
            .map(|data| data.join("ares/models"))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A directory below this one, on the same drive.
    pub fn below(&self, sub: &str) -> Self {
        Self { root: self.root.join(sub), free: self.free }
    }

    /// Removes a file with its marker, and the directories that are empty then, up to this one.
    pub fn remove(&self, source: &Source, file: &File) -> io::Result<()> {
        let path = self.path(source, file);
        fs::remove_file(&path)?;
        let _ = fs::remove_file(self.marker(source, file));
        for parent in path.ancestors().skip(1).take_while(|parent| *parent != self.root) {
            if fs::remove_dir(parent).is_err() {
                break;
            }
        }
        Ok(())
    }

    /// The directory of a repository's files.
    pub fn repository(&self, source: &Source) -> PathBuf {
        self.root.join(source.repository)
    }

    /// Where a file is kept.
    pub fn path(&self, source: &Source, file: &File) -> PathBuf {
        self.repository(source).join(file.path)
    }

    /// Where its download is until all of it was checked.
    pub fn part(&self, source: &Source, file: &File) -> PathBuf {
        beside(&self.path(source, file), &format!("{}.part", file.short()))
    }

    /// The bytes of a file that a fetch would not ask for again: all of a file that is there, or what
    /// its part goes on from.
    pub fn there(&self, source: &Source, file: &File) -> u64 {
        if fs::metadata(self.path(source, file)).is_ok_and(|found| found.len() == file.bytes) {
            return file.bytes;
        }
        let part = self.part(source, file);
        match fs::metadata(&part) {
            Ok(found) => found.len().min(synced_length(&part)).min(file.bytes),
            Err(_) => 0,
        }
    }

    /// The bytes of a quant whose download was begun and is not done, files of it that are whole
    /// counted; `None` where nothing of it is there, and where all of it is.
    pub fn begun(&self, model: &Named, quant: &Quant) -> Option<u64> {
        self.begun_of(&model.source, &quant.files.iter().collect::<Vec<_>>())
    }

    /// [`Dir::begun`] for these files of `source`.
    pub fn begun_of(&self, source: &Source, files: &[&File]) -> Option<u64> {
        let there: u64 = files.iter().map(|file| self.there(source, file)).sum();
        let bytes: u64 = files.iter().map(|file| file.bytes).sum();
        (there > 0 && there < bytes).then_some(there)
    }

    fn marker(&self, source: &Source, file: &File) -> PathBuf {
        beside(&self.path(source, file), "sha256")
    }

    /// What is there of a file. Looks at the file's entry and its marker, and reads nothing of it.
    pub fn kept(&self, source: &Source, file: &File) -> Kept {
        let Ok(metadata) = fs::metadata(self.path(source, file)) else {
            return Kept::Missing;
        };
        let marked = Marker::read(&self.marker(source, file));
        let now = |marked: &Marker| {
            file.is(&marked.sha256)
                && marked.bytes == file.bytes
                && marked.changed == changed(&metadata)
        };
        if metadata.is_file() && metadata.len() == file.bytes && marked.as_ref().is_some_and(now) {
            Kept::Ready
        } else {
            Kept::Unchecked
        }
    }

    /// Whether every file of a quant is ready.
    pub fn has(&self, model: &Named, quant: &Quant) -> bool {
        self.has_files(&model.source, &quant.files.iter().collect::<Vec<_>>())
    }

    /// Whether every one of these files of `source` is ready.
    pub fn has_files(&self, source: &Source, files: &[&File]) -> bool {
        files.iter().all(|file| self.kept(source, file) == Kept::Ready)
    }

    /// The path a quant is loaded by: its first file.
    pub fn first(&self, model: &Named, quant: &Quant) -> PathBuf {
        self.path(&model.source, &quant.files[0])
    }

    /// Writes the marker of a file whose bytes were found to have `sha256` (the table's, or one of
    /// its older ones) as it was at `metadata`: a file that changed since does not go by it.
    pub(crate) fn mark(
        &self,
        source: &Source,
        file: &File,
        sha256: &str,
        metadata: &Metadata,
    ) -> io::Result<()> {
        let marker =
            Marker { sha256: sha256.to_owned(), bytes: metadata.len(), changed: changed(metadata) };
        write_whole(&self.marker(source, file), marker.text().as_bytes())
    }

    /// A ready file anywhere in the directory with the bytes of `file`: found by its marker.
    pub(crate) fn same_bytes(&self, file: &File) -> Option<PathBuf> {
        fn look(dir: &Path, depth: usize, file: &File) -> Option<PathBuf> {
            for entry in fs::read_dir(dir).ok()?.flatten() {
                let path = entry.path();
                let Ok(kind) = entry.file_type() else { continue };
                if kind.is_dir() && depth > 0 {
                    if let Some(found) = look(&path, depth - 1, file) {
                        return Some(found);
                    }
                } else if kind.is_file()
                    && path.extension().is_some_and(|extension| extension == "sha256")
                    && let Some(marker) = Marker::read(&path)
                    && marker.sha256 == file.sha256
                {
                    let marked = path.with_extension("");
                    let Ok(metadata) = fs::metadata(&marked) else { continue };
                    if metadata.len() == marker.bytes
                        && marker.bytes == file.bytes
                        && changed(&metadata) == marker.changed
                    {
                        return Some(marked);
                    }
                }
            }
            None
        }
        // Owner, repository, folder of a quant.
        look(&self.root, 4, file)
    }

    /// The bytes free on the directory's drive, or of the nearest directory above it that is there.
    pub fn free(&self) -> io::Result<u64> {
        if let Some(free) = self.free {
            return Ok(free);
        }
        let mut path = self.root.as_path();
        while !path.exists() {
            match path.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => path = parent,
                _ => {
                    path = Path::new(".");
                    break;
                }
            }
        }
        let name = std::ffi::CString::new(path.as_os_str().as_bytes())?;
        let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: the path is a C string and the place is one `statvfs`, which the call fills when
        // it answers 0.
        let stat = unsafe {
            if libc::statvfs(name.as_ptr(), stat.as_mut_ptr()) != 0 {
                return Err(io::Error::last_os_error());
            }
            stat.assume_init()
        };
        Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
    }

    /// What Ares once recommended of a model's quants, kept so that a second start does not fetch
    /// another one: the name of the quant, the first word of the file.
    pub fn recommended(&self, model: &Named) -> Option<&'static Quant> {
        let text = fs::read_to_string(self.recommendation(model)).ok()?;
        quant_of(model, text.split_whitespace().next()?)
    }

    /// Keeps the recommendation of a model's quant, with the reason for whoever reads the file.
    pub fn keep_recommended(&self, model: &Named, quant: &Quant, why: &str) -> io::Result<()> {
        let path = self.recommendation(model);
        fs::create_dir_all(path.parent().unwrap_or(&self.root))?;
        write_whole(&path, format!("{}\n{why}\n", quant.name).as_bytes())
    }

    /// Where the recommendation of a model is kept; deleted, Ares recommends anew.
    pub fn recommendation(&self, model: &Named) -> PathBuf {
        self.repository(&model.source).join("recommended")
    }
}

fn quant_of(model: &Named, name: &str) -> Option<&'static Quant> {
    model.quants.iter().find(|quant| quant.name == name)
}

/// The file beside a part that says how much of it is on the drive.
pub(crate) fn synced(part: &Path) -> PathBuf {
    beside(part, "synced")
}

/// How much of a part is known to be on the drive: nothing, where nothing says so.
pub(crate) fn synced_length(part: &Path) -> u64 {
    let text = fs::read_to_string(synced(part)).unwrap_or_default();
    text.trim().parse().unwrap_or(0)
}

/// Writes a small file under a name of its own and gives it its name when it is whole.
pub fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_through(&beside(path, &format!("{}.new", std::process::id())), path, bytes)
}

/// [`write_whole`] with the name it has until then.
pub(crate) fn write_through(new: &Path, path: &Path, bytes: &[u8]) -> io::Result<()> {
    let written = (|| {
        let mut file = OpenOptions::new().create(true).truncate(true).write(true).open(new)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(new, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(new);
    }
    written
}

/// Reads `reader` to its end through `hash`, and says how many bytes it was; `None` when `stop` was
/// set before the end.
pub(crate) fn hash_rest(
    reader: &mut dyn Read,
    hash: &mut Sha256,
    stop: &AtomicBool,
) -> io::Result<Option<u64>> {
    let mut block = vec![0; 1 << 20];
    let mut bytes = 0;
    loop {
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        match reader.read(&mut block) {
            Ok(0) => return Ok(Some(bytes)),
            Ok(n) => {
                hash.update(&block[..n]);
                bytes += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// The sha256 of `data` in hexadecimal digits.
pub(crate) fn sha256(data: &[u8]) -> String {
    hex(Sha256::new_with_prefix(data))
}

/// A sha256 in hexadecimal digits.
pub(crate) fn hex(hash: Sha256) -> String {
    hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}
