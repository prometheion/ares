//! The copies of a model's files on other drives: where they are, and what is checked before
//! a byte of one is used.

use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ares_gguf::Gguf;

use crate::error::{Error, Result};
use crate::file::{self, OpenCopy};
use crate::own::{LOCK_WAIT, OwnCopy};

/// The copies of the files of a model ([`ModelCopies::find`]); none by default.
#[derive(Clone, Debug, Default)]
pub struct ModelCopies {
    /// The copies of each part of the model, without the model's own file.
    parts: Vec<Vec<PathBuf>>,
    /// The directories that have no copy of each part: Ares makes its own there
    /// ([`ModelCopies::make_own`]).
    dirs: Vec<Vec<PathBuf>>,
    /// The copies that Ares makes itself, of each part.
    own: Vec<Vec<Arc<OwnCopy>>>,
}

/// A directory in which [`ModelCopies::make_own`] makes no copy of a part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoOwnCopy {
    /// It is on a drive that is read already.
    SameDrive(SameDrive),
    /// It cannot be used: why.
    Refused { dir: PathBuf, why: String },
}

/// A copy that [`ModelCopies::on_other_drives`] left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SameDrive {
    pub path: PathBuf,
    /// The file on the same drive that is read instead, and the drive's name.
    pub beside: PathBuf,
    pub drive: String,
}

impl ModelCopies {
    /// Finds the copies of the parts of `gguf` at `places` and checks them.
    ///
    /// A place is a directory that holds copies under the parts' file names, or such a copy
    /// itself, whose directory is then searched (as the path of a split model names one of its
    /// files). For a model of one file it may be a copy under any name. A place need not hold
    /// every part: in a directory Ares can make its own copy of the others
    /// ([`ModelCopies::make_own`]), and without one they are read where the model is
    /// ([`ModelCopies::missing`]).
    ///
    /// # Errors
    ///
    /// A place that is not there, a file that is no copy of a part, and a copy that is not the part: another size,
    /// another header (the metadata, and the names, shapes, types and offsets of the tensors),
    /// or other bytes at one of some thousand places spread over the file. That catches another
    /// quant, another version and a copy with missing stretches; it does not prove the copies
    /// equal.
    pub fn find<P: AsRef<Path>>(gguf: &Gguf, places: &[P]) -> Result<Self> {
        let n_parts = gguf.n_parts();
        // The file of a table that stands in for the model's own is a part here and no file of
        // the model.
        let own = n_parts - usize::from(gguf.replacing().is_some());
        let mut parts = vec![Vec::new(); n_parts];
        let mut dirs = vec![Vec::new(); n_parts];
        for place in places {
            let place = place.as_ref();
            let refuse = |reason: String| Error::Copies { place: place.to_owned(), reason };
            let found = std::fs::metadata(place).map_err(|e| refuse(e.to_string()))?;
            let named = |n: usize| gguf.path(n as u16).file_name() == place.file_name();
            if !found.is_dir() && own == 1 && !(1..n_parts).any(named) {
                parts[0].push(place.to_owned());
                continue;
            }
            let dir = match found.is_dir() {
                true => place,
                false if (0..n_parts).any(named) => place.parent().unwrap_or(Path::new("")),
                false => {
                    return Err(refuse(format!(
                        "the model has {own} files and none of this name; name the directory \
                         of the copies"
                    )));
                }
            };
            for (part, copies) in parts.iter_mut().enumerate() {
                let Some(name) = gguf.path(part as u16).file_name() else { continue };
                let copy = dir.join(name);
                // What is there and cannot be read is an error of its own, below.
                if copy.symlink_metadata().is_ok() {
                    copies.push(copy);
                } else if found.is_dir() {
                    dirs[part].push(dir.to_owned());
                }
            }
        }
        for (part, copies) in parts.iter().enumerate() {
            for copy in copies {
                check(gguf, part as u16, copy)?;
            }
        }
        Ok(Self { parts, dirs, own: Vec::new() })
    }

    /// Leaves out every copy on a drive that is read already, by the model's own file or by a
    /// copy before it: two files on one drive are no faster than one. Returns those left out.
    pub fn on_other_drives(&mut self, gguf: &Gguf) -> Result<Vec<SameDrive>> {
        let mut left_out = Vec::new();
        for (part, copies) in self.parts.iter_mut().enumerate() {
            let own = gguf.path(part as u16);
            let mut held = vec![(file::disk_of(own)?, own.to_owned())];
            for path in std::mem::take(copies) {
                let disk = file::disk_of(&path)?;
                match held.iter().find(|(held, _)| *held == disk) {
                    Some((_, beside)) => left_out.push(SameDrive {
                        path,
                        beside: beside.clone(),
                        drive: disk.info().name,
                    }),
                    None => {
                        held.push((disk, path.clone()));
                        copies.push(path);
                    }
                }
            }
        }
        Ok(left_out)
    }

    /// Opens the copies that Ares makes itself, or starts empty ones, in the directories that have
    /// no other: of each part that `wanted` names byte ranges of, which are what the model reads
    /// while it runs. Only files are opened here; a [`Copier`](crate::Copier) fills them. Returns
    /// the directories left out. To be called after [`ModelCopies::on_other_drives`].
    pub fn make_own(
        &mut self,
        gguf: &Gguf,
        wanted: &[(usize, Range<u64>)],
    ) -> Result<Vec<NoOwnCopy>> {
        let mut left_out = Vec::new();
        let deadline = Instant::now() + LOCK_WAIT;
        let n_parts = self.parts.len();
        self.own = vec![Vec::new(); n_parts];
        for part in 0..n_parts {
            let ranges: Vec<Range<u64>> =
                wanted.iter().filter(|(of, _)| *of == part).map(|(_, r)| r.clone()).collect();
            if ranges.is_empty() {
                continue;
            }
            let mut held = Vec::new();
            for path in std::iter::once(gguf.path(part as u16))
                .chain(self.parts[part].iter().map(PathBuf::as_path))
            {
                held.push((file::disk_of(path)?, path.to_owned()));
            }
            for dir in std::mem::take(&mut self.dirs[part]) {
                let disk = file::disk_of(&dir)?;
                if let Some((_, beside)) = held.iter().find(|(held, _)| *held == disk) {
                    left_out.push(NoOwnCopy::SameDrive(SameDrive {
                        path: dir,
                        beside: beside.clone(),
                        drive: disk.info().name,
                    }));
                    continue;
                }
                match OwnCopy::open(gguf, part as u16, &dir, &ranges, deadline) {
                    Ok(own) => {
                        held.push((disk, own.path().to_owned()));
                        self.own[part].push(own);
                    }
                    Err(why) => left_out.push(NoOwnCopy::Refused { dir, why }),
                }
            }
        }
        Ok(left_out)
    }

    #[cfg(test)]
    pub(crate) fn with_own(own: Vec<Vec<Arc<OwnCopy>>>) -> Self {
        Self { own, ..Self::default() }
    }

    /// The copies of part `part` that Ares makes itself.
    pub fn own_of_part(&self, part: usize) -> &[Arc<OwnCopy>] {
        self.own.get(part).map_or(&[], Vec::as_slice)
    }

    /// Every copy that Ares makes itself, with its part.
    pub fn own(&self) -> impl Iterator<Item = (usize, Arc<OwnCopy>)> + '_ {
        let of = |(part, own): (usize, &Vec<Arc<OwnCopy>>)| {
            own.iter().map(move |own| (part, Arc::clone(own))).collect::<Vec<_>>()
        };
        self.own.iter().enumerate().flat_map(of)
    }

    /// The copies of part `part` of the model that were there, made by hand.
    pub fn of_part(&self, part: usize) -> &[PathBuf] {
        self.parts.get(part).map_or(&[], Vec::as_slice)
    }

    /// Whether no part has a copy.
    pub fn is_empty(&self) -> bool {
        self.parts.iter().all(Vec::is_empty) && self.own.iter().all(Vec::is_empty)
    }

    /// The parts without a copy, if any part has one.
    pub fn missing(&self) -> Vec<usize> {
        match self.is_empty() {
            true => Vec::new(),
            false => (0..self.parts.len())
                .filter(|part| self.parts[*part].is_empty() && self.own_of_part(*part).is_empty())
                .collect(),
        }
    }
}

/// Checks that `copy` is part `part` of `gguf`, as far as [`ModelCopies::find`] says.
fn check(gguf: &Gguf, part: u16, copy: &Path) -> Result<()> {
    let own = file::open(gguf.path(part), false)?;
    let other = file::open(copy, false)?;
    let pair = [own, other];
    file::check_sizes(&pair)?;
    // The header is everything before the part's first tensor.
    let header = gguf.tensors().iter().filter(|t| t.part == part).map(|t| t.offset).min();
    let header = header.unwrap_or(pair[0].size).min(pair[0].size);
    if let Some(at) = first_difference(&pair[0].file, gguf.path(part), &pair[1].file, copy, header)?
    {
        return Err(Error::CopyHeader {
            path: gguf.path(part).to_owned(),
            other: copy.to_owned(),
            offset: at,
        });
    }
    file::check_copies(&pair)?;
    match sampled_difference(&pair[0], &pair[1])? {
        Some(offset) => Err(Error::CopyDiffers {
            path: gguf.path(part).to_owned(),
            other: copy.to_owned(),
            offset,
        }),
        None => Ok(()),
    }
}

/// A place in which two files of one size differ, of [`PLACES`] blocks spread over them: a
/// stretch that is missing in a copy of the full size (a download that was not finished) is found
/// where it is longer than the space between two.
fn sampled_difference(a: &OpenCopy, b: &OpenCopy) -> Result<Option<u64>> {
    const PLACES: u64 = 1024;
    const BLOCK: u64 = 4096;
    const THREADS: u64 = 16;
    let Some(span) = a.size.checked_sub(BLOCK) else { return Ok(None) };
    let differs = &|thread: u64| -> Result<Option<u64>> {
        let (mut left, mut right) = ([0u8; BLOCK as usize], [0u8; BLOCK as usize]);
        for place in (thread..PLACES).step_by(THREADS as usize) {
            let at = (u128::from(span) * u128::from(place) / u128::from(PLACES - 1)) as u64;
            read_at(&a.file, &a.path, at, &mut left)?;
            read_at(&b.file, &b.path, at, &mut right)?;
            if let Some(n) = left.iter().zip(&right).position(|(a, b)| a != b) {
                return Ok(Some(at + n as u64));
            }
        }
        Ok(None)
    };
    let found = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS).map(|n| scope.spawn(move || differs(n))).collect();
        threads.into_iter().map(|t| t.join().expect("a thread that reads samples")).collect()
    });
    let found: Vec<Result<Option<u64>>> = found;
    Ok(found.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().min())
}

fn read_at(file: &File, path: &Path, offset: u64, into: &mut [u8]) -> Result<()> {
    file.read_exact_at(into, offset).map_err(|source| Error::Io {
        path: path.to_owned(),
        offset,
        len: into.len(),
        source,
    })
}

/// The first of the `len` first bytes in which two files differ.
fn first_difference(
    a: &File,
    a_path: &Path,
    b: &File,
    b_path: &Path,
    len: u64,
) -> Result<Option<u64>> {
    const PIECE: usize = 1 << 20;
    let (mut left, mut right) = (vec![0u8; PIECE], vec![0u8; PIECE]);
    let mut at = 0;
    while at < len {
        let n = (len - at).min(PIECE as u64) as usize;
        read_at(a, a_path, at, &mut left[..n])?;
        read_at(b, b_path, at, &mut right[..n])?;
        if let Some(differs) = left[..n].iter().zip(&right[..n]).position(|(a, b)| a != b) {
            return Ok(Some(at + differs as u64));
        }
        at += n as u64;
    }
    Ok(None)
}
