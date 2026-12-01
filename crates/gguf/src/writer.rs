//! A GGUF writer for files that are too large to build in memory.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use ares_core::GgmlType;
use ares_core::units::align_up;

use crate::builder::{ALIGNMENT, GgufBuilder, put_str};
use crate::{Dims, TensorInfo};

/// What a temporary name ends in, behind the file's own name.
const NEW: &str = ".new";

/// A tensor a [`Writer`] is told of before its data comes.
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub name: String,
    pub dims: Dims,
    pub ty: GgmlType,
}

impl Planned {
    /// Its size, when it is whole blocks of its type.
    pub fn size(&self) -> Option<u64> {
        let whole = self.dims.get(0).is_multiple_of(u64::from(self.ty.block_values()));
        self.ty.bytes_for(self.dims.n_values()?).filter(|_| whole)
    }

    /// Whether `info` is this tensor, as a file's directory has it.
    pub fn is(&self, info: &TensorInfo) -> bool {
        info.name == self.name && info.dims == self.dims && info.ty == self.ty
    }
}

/// Writes a GGUF file, its tensors in the order they were planned, a piece at a time.
///
/// The file has a temporary name until [`Writer::finish`]: whoever reads a file under its real name
/// reads one that is whole and on the drive. The temporary file is locked while it is written and
/// removed when the writer is dropped before its end; one that a crash left is removed by
/// [`Writer::sweep`].
#[derive(Debug)]
pub struct Writer {
    path: PathBuf,
    new: PathBuf,
    out: BufWriter<File>,
    /// The bytes of each tensor's data and of the padding behind it.
    sizes: Vec<(u64, u64)>,
    at: usize,
    /// Bytes of the tensor at `at` that are still to come.
    left: u64,
    named: bool,
}

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what)
}

impl Writer {
    /// A writer of the file `path` with the metadata of `meta` (its tensors are not taken) and the
    /// tensors of `planned`. The directory has to be there.
    pub fn create(path: &Path, meta: &GgufBuilder, planned: &[Planned]) -> io::Result<Self> {
        let mut head = meta.head(planned.len() as u64);
        let mut sizes = Vec::with_capacity(planned.len());
        let mut offset = 0u64;
        for tensor in planned {
            let too_large = || invalid(format!("tensor '{}' is of no possible size", tensor.name));
            let size = tensor.size().ok_or_else(too_large)?;
            let end = offset.checked_add(size).ok_or_else(too_large)?;
            let padded = align_up(end, ALIGNMENT).ok_or_else(too_large)?;
            put_str(&mut head, tensor.name.as_bytes());
            head.extend_from_slice(&(tensor.dims.as_slice().len() as u32).to_le_bytes());
            for dim in tensor.dims.as_slice() {
                head.extend_from_slice(&dim.to_le_bytes());
            }
            head.extend_from_slice(&tensor.ty.id().to_le_bytes());
            head.extend_from_slice(&offset.to_le_bytes());
            sizes.push((size, padded - end));
            offset = padded;
        }
        let padded = align_up(head.len() as u64, ALIGNMENT).expect("a header is small");
        head.resize(padded as usize, 0);

        // A name no other writer of this file has, in this process or another (which may have the
        // same number in a container of its own).
        let since = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
        let mut name = path.file_name().unwrap_or_default().to_owned();
        name.push(format!(".{}-{:x}{NEW}", std::process::id(), since.as_nanos()));
        let new = path.with_file_name(name);
        let file = OpenOptions::new().create_new(true).write(true).open(&new)?;
        let mut writer = Self {
            path: path.to_owned(),
            new,
            out: BufWriter::with_capacity(1 << 20, file),
            sizes,
            at: 0,
            left: 0,
            named: false,
        };
        // Who holds no lock on it has died. A file system without locks keeps what a crash leaves.
        let _ = writer.out.get_ref().try_lock();
        writer.left = writer.sizes.first().map_or(0, |(size, _)| *size);
        writer.out.write_all(&head)?;
        writer.skip_whole()?;
        Ok(writer)
    }

    /// Writes the next bytes of the tensors' data. They may not reach over the end of the tensor
    /// that is being written.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        let left = self.left.checked_sub(bytes.len() as u64).ok_or_else(|| {
            invalid(format!("{} bytes more than tensor {} has", bytes.len(), self.at))
        })?;
        self.out.write_all(bytes)?;
        self.left = left;
        self.skip_whole()
    }

    /// Goes on to the next tensor that has bytes to come.
    fn skip_whole(&mut self) -> io::Result<()> {
        while self.left == 0 && self.at < self.sizes.len() {
            let padding = self.sizes[self.at].1 as usize;
            self.out.write_all(&[0; ALIGNMENT as usize][..padding])?;
            self.at += 1;
            self.left = self.sizes.get(self.at).map_or(0, |(size, _)| *size);
        }
        Ok(())
    }

    /// Writes what is buffered to the drive, hands the file to `check` under its temporary name, and
    /// gives it its own when that is content. A file of that name is replaced.
    pub fn finish<E: From<io::Error>>(
        mut self,
        check: impl FnOnce(&Path) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.at < self.sizes.len() {
            let what = format!("tensor {} of {} is not whole", self.at, self.sizes.len());
            return Err(invalid(what).into());
        }
        self.out.flush()?;
        self.out.get_ref().sync_all()?;
        check(&self.new)?;
        fs::rename(&self.new, &self.path)?;
        self.named = true;
        match self.path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            Some(parent) => File::open(parent)?.sync_all()?,
            None => File::open(".")?.sync_all()?,
        }
        Ok(())
    }

    /// Removes from `dir` what writers left there that died before their end.
    pub fn sweep(dir: &Path) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let left = entry.file_name().to_string_lossy().ends_with(NEW);
            if left && File::open(&path).is_ok_and(|file| file.try_lock().is_ok()) {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if !self.named {
            let _ = fs::remove_file(&self.new);
        }
    }
}
