//! The drive the models lie on: what Linux says it is, and how fast a model
//! file reads from it, in order and at random places.
//!
//! The reads bypass the page cache (`O_DIRECT`), as the engine's reads of
//! weights and of experts do where the file system allows it, so that what
//! RAM holds of the file does not count as the drive's speed. A file system
//! without direct I/O is read through the cache, and the report says so.
//!
//! The random reads are of 1 MiB at places spread over the file, from four
//! threads at once: about the size of an expert that Flash-Next reads while it
//! runs, and a queue the drive can serve in parallel.

use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;

/// The drive, and what the read test gave.
#[derive(Debug, Clone, Serialize)]
pub struct Drive {
    /// The directory of the models.
    pub path: String,
    /// The block device under it, `nvme0n1`, when Linux says.
    pub device: Option<String>,
    /// The drive's model, `/sys/block/<device>/device/model`.
    pub model: Option<String>,
    pub rotational: Option<bool>,
    /// The file system, `ext4`.
    pub filesystem: Option<String>,
    /// The file that was read.
    pub file: Option<String>,
    /// Whether the reads went past the page cache.
    pub direct_io: bool,
    pub sequential: Option<Rate>,
    pub random: Option<Rate>,
    pub error: Option<String>,
}

/// What one read test gave.
#[derive(Debug, Clone, Serialize)]
pub struct Rate {
    pub bytes: u64,
    pub block_bytes: u64,
    pub threads: u32,
    pub seconds: f64,
    pub bytes_per_second: f64,
}

/// The bytes to read in each test.
#[derive(Debug, Clone, Copy)]
pub struct Amount {
    pub sequential: u64,
    pub random: u64,
}

const SEQUENTIAL_BLOCK: usize = 8 << 20;
const RANDOM_BLOCK: usize = 1 << 20;
const RANDOM_THREADS: u32 = 4;
/// The alignment direct I/O asks of buffers, offsets and lengths.
const ALIGN: usize = 4096;

/// Describes the drive of `dir` and reads `file` (a model file on it).
pub fn test(dir: &Path, file: Option<&Path>, amount: Amount) -> Drive {
    let mount = mount_of(dir);
    let device = mount.as_ref().and_then(|(source, _)| block_device(source));
    let sys = |name: &str| {
        let device = device.as_ref()?;
        std::fs::read_to_string(format!("/sys/block/{device}/{name}"))
            .ok()
            .map(|text| text.trim().to_owned())
    };
    let mut drive = Drive {
        path: dir.display().to_string(),
        model: sys("device/model"),
        rotational: sys("queue/rotational").map(|r| r == "1"),
        device: device.clone(),
        filesystem: mount.map(|(_, fs)| fs),
        file: file.map(|f| f.display().to_string()),
        direct_io: false,
        sequential: None,
        random: None,
        error: None,
    };
    let Some(file) = file else {
        drive.error = Some("no model file to read".into());
        return drive;
    };
    match read_test(file, amount) {
        Ok((direct, sequential, random)) => {
            drive.direct_io = direct;
            drive.sequential = Some(sequential);
            drive.random = Some(random);
        }
        Err(error) => drive.error = Some(format!("{}: {error}", file.display())),
    }
    drive
}

/// Whether the drive under `dir`, or under the nearest directory above it that is there, turns, as
/// Linux says it.
pub(crate) fn rotational(dir: &Path) -> Option<bool> {
    let there = dir.ancestors().find(|path| path.exists()).unwrap_or(Path::new("."));
    let (source, _) = mount_of(there)?;
    let device = block_device(&source)?;
    let text = std::fs::read_to_string(format!("/sys/block/{device}/queue/rotational")).ok()?;
    Some(text.trim() == "1")
}

/// The mount that holds `path`: its source and its file system, from
/// `/proc/self/mountinfo` (the longest mount point that is a prefix of it).
fn mount_of(path: &Path) -> Option<(String, String)> {
    let path = std::fs::canonicalize(path).ok()?;
    let info = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    mount_in(&info, &path)
}

fn mount_in(info: &str, path: &Path) -> Option<(String, String)> {
    let mut best: Option<(usize, String, String)> = None;
    for line in info.lines() {
        // id parent major:minor root mount-point options... - fstype source super-options
        let fields: Vec<&str> = line.split_whitespace().collect();
        let Some(dash) = fields.iter().position(|f| *f == "-") else { continue };
        let (Some(point), Some(fs), Some(source)) =
            (fields.get(4), fields.get(dash + 1), fields.get(dash + 2))
        else {
            continue;
        };
        let point = point.replace("\\040", " ");
        if path.starts_with(&point) && best.as_ref().is_none_or(|(len, ..)| point.len() >= *len) {
            best = Some((point.len(), (*source).to_owned(), (*fs).to_owned()));
        }
    }
    best.map(|(_, source, fs)| (source, fs))
}

/// The whole drive of a mount's source (`/dev/nvme0n1p2`: `nvme0n1`), as
/// `/sys/class/block` links a partition to its drive.
fn block_device(source: &str) -> Option<String> {
    let name = Path::new(source).file_name()?.to_string_lossy().into_owned();
    let link = std::fs::canonicalize(format!("/sys/class/block/{name}")).ok()?;
    // A partition's directory lies inside its drive's.
    if link.join("partition").exists() {
        let parent: PathBuf = link.parent()?.to_owned();
        return Some(parent.file_name()?.to_string_lossy().into_owned());
    }
    Some(name)
}

/// A buffer whose start meets the alignment of direct I/O.
struct Aligned {
    bytes: Vec<u8>,
    start: usize,
    len: usize,
}

impl Aligned {
    fn new(len: usize) -> Self {
        let bytes = vec![0u8; len + ALIGN];
        let start = bytes.as_ptr().align_offset(ALIGN);
        Self { bytes, start, len }
    }

    fn slice(&mut self, len: usize) -> &mut [u8] {
        &mut self.bytes[self.start..self.start + len.min(self.len)]
    }
}

/// Opens `file` for reads past the page cache, else through it: whether it
/// is direct, and the file.
fn open(file: &Path) -> std::io::Result<(bool, File)> {
    match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(file) {
        Ok(opened) => Ok((true, opened)),
        Err(_) => Ok((false, File::open(file)?)),
    }
}

/// Reads `amount.sequential` bytes in order from the start of the file and
/// `amount.random` bytes at places spread over it; a file smaller than an
/// amount is read whole, as often as it takes.
fn read_test(file: &Path, amount: Amount) -> std::io::Result<(bool, Rate, Rate)> {
    let (direct, opened) = open(file)?;
    let size = opened.metadata()?.len();
    let usable = size / ALIGN as u64 * ALIGN as u64;
    if usable < RANDOM_BLOCK as u64 {
        return Err(std::io::Error::other("the file is smaller than one read"));
    }
    // In order.
    let mut buffer = Aligned::new(SEQUENTIAL_BLOCK);
    let begun = Instant::now();
    let (mut read, mut at) = (0u64, 0u64);
    while read < amount.sequential {
        let len = SEQUENTIAL_BLOCK.min((usable - at) as usize);
        let got = opened.read_at(buffer.slice(len), at)?;
        if got == 0 {
            break;
        }
        read += got as u64;
        at += got as u64;
        if at + ALIGN as u64 > usable {
            at = 0;
        }
    }
    let sequential = rate(read, SEQUENTIAL_BLOCK, 1, begun.elapsed().as_secs_f64());

    let random = random_reads(&opened, usable, amount.random)?;
    Ok((direct, sequential, random))
}

/// The rate at which `file` reads `bytes` at random places spread over it, from several threads
/// (as the self-check's test at random places), and whether the reads went past the page cache:
/// what a load takes as the price of an expert read from the drive (`ares_runtime::worth::ExpertPrices::drive`).
pub(crate) fn random_rate(file: &Path, bytes: u64) -> std::io::Result<(bool, Rate)> {
    let (direct, opened) = open(file)?;
    let usable = opened.metadata()?.len() / ALIGN as u64 * ALIGN as u64;
    if usable < RANDOM_BLOCK as u64 {
        return Err(std::io::Error::other("the file is smaller than one read"));
    }
    Ok((direct, random_reads(&opened, usable, bytes)?))
}

/// Reads `amount` bytes of the first `usable` of `opened` at random places, from
/// [`RANDOM_THREADS`] threads at once.
fn random_reads(opened: &File, usable: u64, amount: u64) -> std::io::Result<Rate> {
    let blocks = usable / RANDOM_BLOCK as u64;
    let per_thread = amount.div_ceil(u64::from(RANDOM_THREADS) * RANDOM_BLOCK as u64);
    let begun = Instant::now();
    let read: u64 = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..RANDOM_THREADS)
            .map(|thread| {
                scope.spawn(move || -> std::io::Result<u64> {
                    let mut buffer = Aligned::new(RANDOM_BLOCK);
                    let mut draw = 0x2545_f491_4f6c_dd1d_u64 ^ (u64::from(thread) << 32) | 1;
                    let mut read = 0;
                    for _ in 0..per_thread {
                        draw ^= draw << 13;
                        draw ^= draw >> 7;
                        draw ^= draw << 17;
                        let at = (draw >> 8) % blocks * RANDOM_BLOCK as u64;
                        read += opened.read_at(buffer.slice(RANDOM_BLOCK), at)? as u64;
                    }
                    Ok(read)
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().expect("a read thread")).sum::<std::io::Result<u64>>()
    })?;
    Ok(rate(read, RANDOM_BLOCK, RANDOM_THREADS, begun.elapsed().as_secs_f64()))
}

fn rate(bytes: u64, block: usize, threads: u32, seconds: f64) -> Rate {
    Rate {
        bytes,
        block_bytes: block as u64,
        threads,
        seconds,
        bytes_per_second: if seconds > 0.0 { bytes as f64 / seconds } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_mount_point_holds_a_path() {
        let info = "22 1 0:21 / / rw - btrfs /dev/nvme0n1p2 rw\n\
                    40 22 0:40 / /home rw shared:2 - btrfs /dev/nvme0n1p2 rw\n\
                    41 22 8:17 / /mnt/data\\040disk rw - ext4 /dev/sdb1 rw\n";
        assert_eq!(
            mount_in(info, Path::new("/mnt/data disk/models")),
            Some(("/dev/sdb1".into(), "ext4".into()))
        );
        assert_eq!(
            mount_in(info, Path::new("/home/a/models")),
            Some(("/dev/nvme0n1p2".into(), "btrfs".into()))
        );
        assert_eq!(
            mount_in(info, Path::new("/var")),
            Some(("/dev/nvme0n1p2".into(), "btrfs".into()))
        );
    }

    #[test]
    fn a_file_is_read_in_order_and_at_random() {
        let dir = std::env::temp_dir().join(format!("ares-drive-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.bin");
        std::fs::write(&file, vec![7u8; 3 << 20]).unwrap();
        let drive = test(&dir, Some(&file), Amount { sequential: 5 << 20, random: 4 << 20 });
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(drive.error, None);
        let sequential = drive.sequential.unwrap();
        assert!(sequential.bytes >= 5 << 20, "{sequential:?}");
        let random = drive.random.unwrap();
        assert_eq!(random.bytes, 4 << 20);
        assert!(random.bytes_per_second > 0.0);
    }
}
