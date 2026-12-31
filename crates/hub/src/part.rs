//! The part of a download on the disk, and how much of it a loss of power cannot take.
//!
//! What is written to a file reaches the drive when the kernel gets to it, and after a crash of the
//! machine the tail of a part may be zeros. So the part is synced while it grows, and the length that
//! was synced stands in a small file beside it (`<part>.synced`, written atomically): a later start cuts
//! the part back to that length. A download that ends in order syncs all of it and loses nothing.

use std::fs::{self, File as DiskFile, OpenOptions, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::client::Pace;
use crate::dir::{self, Dir, Kept};
use crate::fetch::{FetchError, io_error};
use crate::table::{File, Source};

/// The part of one file, locked for this process.
pub(crate) struct Part {
    disk: DiskFile,
    path: PathBuf,
    have: u64,
    hash: Sha256,
    /// The bytes written since the last sync, and when that was.
    unsynced: u64,
    synced_at: Instant,
    /// A sync failed: what the drive holds is not known, and the side file stays as it is.
    broken: bool,
}

/// Writes the length of a part that is on the drive.
fn note(part: &Path, synced: u64) -> io::Result<()> {
    let side = dir::synced(part);
    // The part is locked, so the new file needs no name of its own process.
    dir::write_through(&dir::beside(&side, "new"), &side, format!("{synced}\n").as_bytes())
}

impl Part {
    /// Opens the part of a file. `None`: the file got its name meanwhile.
    pub fn open(dir: &Dir, source: &Source, file: &File) -> Result<Option<Self>, FetchError> {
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
            // Another process may have finished it between the opening and the lock, and given it
            // its name: what is open here is then the model file itself.
            let same = same(&part);
            // From here on the drop unlocks it, on every way out.
            let part = Self {
                disk: part,
                path: path.clone(),
                have: 0,
                hash: Sha256::new(),
                unsynced: 0,
                synced_at: Instant::now(),
                broken: false,
            };
            if !same.map_err(io_error(&path))? {
                continue;
            }
            if dir.kept(source, file) == Kept::Ready {
                remove(&path).map_err(io_error(&path))?;
                return Ok(None);
            }
            return Ok(Some(part));
        }
    }

    /// The bytes it holds.
    pub fn have(&self) -> u64 {
        self.have
    }

    /// Cuts it back to what is known to be on the drive, at most `bytes` long. [`Part::read`] follows.
    pub fn cut_back(&mut self, bytes: u64) -> Result<u64, FetchError> {
        let at = || io_error(&self.path);
        let length = self.disk.metadata().map_err(at())?.len();
        let have = length.min(dir::synced_length(&self.path));
        // One that is too long is no beginning of this file.
        let have = if have > bytes { 0 } else { have };
        // The side file first: one of an earlier download must not speak for what comes now.
        note(&self.path, have).map_err(at())?;
        self.disk.set_len(have).map_err(at())?;
        dir::sync_parent(&self.path).map_err(at())?;
        self.have = have;
        Ok(have)
    }

    /// Reads what is there for the sha256; what comes is hashed as it comes.
    pub fn read(&mut self, stop: &AtomicBool) -> Result<(), FetchError> {
        self.hash = Sha256::new();
        self.disk.seek(SeekFrom::Start(0)).map_err(io_error(&self.path))?;
        let mut head = (&self.disk).take(self.have);
        let read = dir::hash_rest(&mut head, &mut self.hash, stop).map_err(io_error(&self.path))?;
        read.ok_or(FetchError::Stopped)?;
        Ok(())
    }

    /// Writes what came behind what is there.
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), FetchError> {
        self.disk.write_all(bytes).map_err(io_error(&self.path))?;
        self.hash.update(bytes);
        self.have += bytes.len() as u64;
        self.unsynced += bytes.len() as u64;
        Ok(())
    }

    /// Syncs it when enough came, or enough time went by, since it was synced last.
    pub fn sync_sometimes(&mut self, pace: &Pace) -> Result<(), FetchError> {
        if self.unsynced >= pace.sync_bytes || self.synced_at.elapsed() >= pace.sync_time {
            self.sync()?;
        }
        Ok(())
    }

    /// Writes all of it to the drive, and then that it is there.
    pub fn sync(&mut self) -> Result<(), FetchError> {
        if self.broken || self.unsynced == 0 {
            return Ok(());
        }
        // After a failed sync the kernel may take the same pages for written: no second try.
        self.broken = true;
        self.disk.sync_data().map_err(io_error(&self.path))?;
        note(&self.path, self.have).map_err(io_error(&self.path))?;
        self.broken = false;
        (self.unsynced, self.synced_at) = (0, Instant::now());
        Ok(())
    }

    /// Keeps what came for a later start, after an error or a stop. What cannot be kept is fetched
    /// again then.
    pub fn keep(&mut self) {
        // A write that failed may have left a piece of itself.
        if self.disk.set_len(self.have).is_ok() {
            let _ = self.sync();
        }
    }

    /// Makes it empty, to begin again.
    pub fn empty(&mut self) -> Result<(), FetchError> {
        let at = || io_error(&self.path);
        note(&self.path, 0).map_err(at())?;
        self.disk.set_len(0).map_err(at())?;
        self.disk.seek(SeekFrom::Start(0)).map_err(at())?;
        (self.hash, self.have, self.unsynced) = (Sha256::new(), 0, 0);
        Ok(())
    }

    /// The sha256 of all that is there.
    pub fn sha256(&self) -> String {
        dir::hex(self.hash.clone())
    }

    /// Removes it: none of it is of use.
    pub fn remove(self) -> Result<(), FetchError> {
        remove(&self.path).map_err(io_error(&self.path))
    }

    /// Gives what is whole and checked its name.
    pub fn name(self, dir: &Dir, source: &Source, file: &File) -> Result<(), FetchError> {
        let path = dir.path(source, file);
        self.disk.sync_all().map_err(io_error(&self.path))?;
        let metadata = self.disk.metadata().map_err(io_error(&self.path))?;
        fs::rename(&self.path, &path).map_err(io_error(&path))?;
        dir::sync_parent(&path).map_err(io_error(&path))?;
        dir.mark(source, file, file.sha256, &metadata).map_err(io_error(&path))?;
        let _ = fs::remove_file(dir::synced(&self.path));
        Ok(())
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        // A child forked while the lock was held inherited the open file, and with it the lock
        // until its exec; unlocking here releases it in the child too.
        let _ = self.disk.unlock();
    }
}

/// Removes a part and what stands beside it: the part first, since its side file alone says nothing.
pub(crate) fn remove(part: &Path) -> io::Result<()> {
    fs::remove_file(part)?;
    let _ = fs::remove_file(dir::synced(part));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{File, Source};
    use std::sync::atomic::{AtomicU64, Ordering};

    const SOURCE: Source = Source { repository: "repo", revision: "rev" };
    const FILE: File = File {
        path: "model.gguf",
        bytes: 4,
        sha256: "0000000000000000000000000000000000000000000000000000000000000000",
        older: &[],
    };

    /// A child has every open file until its exec, as a copy of the handle does: the part is
    /// free all the same once it is closed.
    #[test]
    fn a_closed_part_is_free_while_a_copy_of_its_lock_is_open() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "ares-hub-part-lock-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        let dir = Dir::new(&root);
        fs::create_dir_all(dir.repository(&SOURCE)).unwrap();
        let part = Part::open(&dir, &SOURCE, &FILE).unwrap().expect("a part opens");
        let copy = part.disk.try_clone().unwrap();
        drop(part);
        let free = Part::open(&dir, &SOURCE, &FILE).is_ok();
        drop(copy);
        let _ = fs::remove_dir_all(&root);
        assert!(free, "the closed part is free");
    }
}
