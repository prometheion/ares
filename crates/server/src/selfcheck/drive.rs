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
//!
//! An NVMe drive's wear comes from its SMART / health log, where the check may
//! read it: Linux gives that log to root alone (`CAP_SYS_ADMIN`). It is what
//! `--cache-write-budget` spares.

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
    /// What the drive says of its wear, or why it could not be read.
    pub wear: Option<Wear>,
    pub wear_error: Option<String>,
}

/// An NVMe drive's SMART / health log (log page 2), as far as wear goes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Wear {
    /// The share of the drive's rated endurance used up, in percent; past 100 the drive is
    /// beyond it.
    pub used_percent: u8,
    /// The spare blocks left, in percent, and the drive's threshold for them.
    pub spare_percent: u8,
    pub spare_threshold_percent: u8,
    /// The bytes the host wrote and read over the drive's life.
    pub written_bytes: u64,
    pub read_bytes: u64,
    pub power_on_hours: u64,
    /// The drive's critical warning bits; 0: none.
    pub critical_warning: u8,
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
        wear: None,
        wear_error: None,
    };
    match device.as_deref().map(wear) {
        Some(Ok(wear)) => drive.wear = Some(wear),
        Some(Err(why)) => drive.wear_error = Some(why),
        None => {}
    }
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

/// The directory of a place `--model-copy` names, as an absolute path, and the largest model
/// file there: the file itself where it names one.
pub(crate) fn place_of_copy(place: &Path) -> (PathBuf, Option<PathBuf>) {
    let absolute = |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    if !place.is_dir() {
        let file = absolute(place);
        let dir = file.parent().unwrap_or(Path::new("/")).to_owned();
        return (dir, Some(file));
    }
    let dir = absolute(place);
    let files = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|entry| entry.path());
    let largest = files
        .filter(|path| path.extension().is_some_and(|e| e == "gguf"))
        .max_by_key(|path| path.metadata().map_or(0, |m| m.len()));
    (dir, largest)
}

/// The rate at which `files` give `bytes` each at random places, all at once, each as
/// [`random_rate`] reads one: what drives give together while all have work.
pub(crate) fn together(files: &[PathBuf], bytes: u64) -> std::io::Result<Rate> {
    let begun = Instant::now();
    let rates = std::thread::scope(|scope| {
        let reads: Vec<_> =
            files.iter().map(|file| scope.spawn(move || random_rate(file, bytes, 1))).collect();
        reads.into_iter().map(|t| t.join().expect("a read thread")).collect::<Vec<_>>()
    });
    let rates = rates.into_iter().collect::<std::io::Result<Vec<_>>>()?;
    let seconds = begun.elapsed().as_secs_f64();
    let read = rates.iter().map(|rate| rate.fastest.bytes).sum();
    // A faster drive is done before a slower one: each counts for the time it read.
    let bytes_per_second = rates.iter().map(|rate| rate.fastest.bytes_per_second).sum();
    let threads = RANDOM_THREADS * files.len() as u32;
    Ok(Rate { bytes_per_second, ..rate(read, RANDOM_BLOCK, threads, seconds) })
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

/// `struct nvme_passthru_cmd` of `linux/nvme_ioctl.h`.
#[repr(C)]
#[derive(Default)]
struct NvmeCommand {
    opcode: u8,
    flags: u8,
    rsvd1: u16,
    nsid: u32,
    cdw2: u32,
    cdw3: u32,
    metadata: u64,
    addr: u64,
    metadata_len: u32,
    data_len: u32,
    cdw10: u32,
    cdw11: u32,
    cdw12: u32,
    cdw13: u32,
    cdw14: u32,
    cdw15: u32,
    timeout_ms: u32,
    result: u32,
}

/// `NVME_IOCTL_ADMIN_CMD`: `_IOWR('N', 0x41, struct nvme_admin_cmd)`.
const NVME_IOCTL_ADMIN_CMD: libc::c_ulong =
    (3 << 30) | ((std::mem::size_of::<NvmeCommand>() as libc::c_ulong) << 16) | (0x4e << 8) | 0x41;
/// Get Log Page, and the page of SMART / health information, 512 bytes.
const GET_LOG_PAGE: u8 = 0x02;
const HEALTH_LOG: u32 = 0x02;
const HEALTH_LOG_BYTES: usize = 512;

/// The wear of the NVMe drive `device` (`nvme0n1`), from its health log: asked of its
/// controller (`/dev/nvme0`), else of the namespace.
fn wear(device: &str) -> Result<Wear, String> {
    if !device.starts_with("nvme") {
        return Err("read from NVMe drives only".into());
    }
    let controller = std::fs::canonicalize(format!("/sys/block/{device}/device"))
        .ok()
        .and_then(|path| Some(path.file_name()?.to_string_lossy().into_owned()))
        .filter(|name| name.starts_with("nvme") && !name.starts_with("nvme-subsys"));
    let mut last = String::new();
    for path in controller.iter().chain(std::iter::once(&device.to_owned())) {
        let path = format!("/dev/{path}");
        match health_log(&path) {
            Ok(log) => return Ok(parse_health(&log)),
            Err(e) => last = format!("{path}: {e}"),
        }
    }
    let root = if last.contains("ermission") || last.contains("not permitted") {
        " (Linux gives the health log to root alone)"
    } else {
        ""
    };
    Err(format!("{last}{root}"))
}

fn health_log(path: &str) -> std::io::Result<[u8; HEALTH_LOG_BYTES]> {
    let file = File::open(path)?;
    let mut log = [0u8; HEALTH_LOG_BYTES];
    let dwords = (HEALTH_LOG_BYTES / 4 - 1) as u32;
    let mut command = NvmeCommand {
        opcode: GET_LOG_PAGE,
        nsid: u32::MAX,
        addr: log.as_mut_ptr() as u64,
        data_len: HEALTH_LOG_BYTES as u32,
        cdw10: (dwords << 16) | HEALTH_LOG,
        ..NvmeCommand::default()
    };
    // SAFETY: the command names `log`, which lives through the call and is `data_len` bytes
    // long, for the kernel to fill; `command` lives through the call too.
    let done = unsafe {
        libc::ioctl(std::os::fd::AsRawFd::as_raw_fd(&file), NVME_IOCTL_ADMIN_CMD as _, &mut command)
    };
    match done {
        0 => Ok(log),
        e if e < 0 => Err(std::io::Error::last_os_error()),
        status => Err(std::io::Error::other(format!("the drive answered status {status:#x}"))),
    }
}

/// The fields of a health log that say how worn the drive is (NVM Express base specification,
/// "SMART / Health Information"): data units are thousands of 512-byte units.
fn parse_health(log: &[u8; HEALTH_LOG_BYTES]) -> Wear {
    let wide = |at: usize| {
        let bytes: [u8; 16] = log[at..at + 16].try_into().expect("16 bytes");
        u128::from_le_bytes(bytes)
    };
    let narrow = |n: u128| u64::try_from(n).unwrap_or(u64::MAX);
    Wear {
        critical_warning: log[0],
        spare_percent: log[3],
        spare_threshold_percent: log[4],
        used_percent: log[5],
        read_bytes: narrow(wide(32).saturating_mul(512_000)),
        written_bytes: narrow(wide(48).saturating_mul(512_000)),
        power_on_hours: narrow(wide(128)),
    }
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

    let random = random_reads((&opened, 0), usable, amount.random, 0)?;
    Ok((direct, sequential, random))
}

/// The rate at which `file` reads `bytes` at random places spread over it, from several threads
/// (as the self-check's test at random places), and whether the reads went past the page cache:
/// what a load takes as the price of an expert read from the drive
/// (`ares_runtime::worth::ExpertPrices::drive`). The fastest of `rounds` rounds counts, each at
/// other places, and the slowest round's rate comes beside it: other work on the drive (a
/// build that writes, another reader) makes a round slower, never faster. One round measured
/// 0.79 to 1.17 GiB/s from start to start on one machine, and the plan of the near pages of K
/// and V followed it (#363).
pub(crate) fn random_rate(file: &Path, bytes: u64, rounds: u32) -> std::io::Result<RandomRate> {
    random_rate_in(file, 0..file.metadata()?.len(), bytes, rounds)
}

/// [`random_rate`] with the reads inside `range` of the file, which begins on a block: for a file
/// that is not all there.
pub(crate) fn random_rate_in(
    file: &Path,
    range: std::ops::Range<u64>,
    bytes: u64,
    rounds: u32,
) -> std::io::Result<RandomRate> {
    let (direct, opened) = open(file)?;
    let usable = (range.end - range.start) / ALIGN as u64 * ALIGN as u64;
    let opened = (&opened, range.start);
    if usable < RANDOM_BLOCK as u64 {
        return Err(std::io::Error::other("the file is smaller than one read"));
    }
    let mut fastest = random_reads(opened, usable, bytes, 0)?;
    let mut slowest = fastest.bytes_per_second;
    for round in 1..rounds {
        let rate = random_reads(opened, usable, bytes, round)?;
        slowest = slowest.min(rate.bytes_per_second);
        if rate.bytes_per_second > fastest.bytes_per_second {
            fastest = rate;
        }
    }
    Ok(RandomRate { direct, fastest, slowest, rounds: rounds.max(1) })
}

/// What [`random_rate`] measured.
#[derive(Debug, Clone)]
pub(crate) struct RandomRate {
    /// Whether the reads went past the page cache.
    pub direct: bool,
    /// The fastest round, which counts.
    pub fastest: Rate,
    /// The bytes a second of the slowest round.
    pub slowest: f64,
    pub rounds: u32,
}

/// Reads `amount` bytes of the `usable` from `first` on of `opened` at random places, from
/// [`RANDOM_THREADS`] threads at once; `round` draws other places than the rounds before.
fn random_reads(
    (opened, first): (&File, u64),
    usable: u64,
    amount: u64,
    round: u32,
) -> std::io::Result<Rate> {
    let blocks = usable / RANDOM_BLOCK as u64;
    let per_thread = amount.div_ceil(u64::from(RANDOM_THREADS) * RANDOM_BLOCK as u64);
    let begun = Instant::now();
    let read: u64 = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..RANDOM_THREADS)
            .map(|thread| {
                scope.spawn(move || -> std::io::Result<u64> {
                    let mut buffer = Aligned::new(RANDOM_BLOCK);
                    let mut draw = 0x2545_f491_4f6c_dd1d_u64
                        ^ (u64::from(thread) << 32)
                        ^ (u64::from(round) << 48)
                        | 1;
                    let mut read = 0;
                    for _ in 0..per_thread {
                        draw ^= draw << 13;
                        draw ^= draw >> 7;
                        draw ^= draw << 17;
                        let at = first + (draw >> 8) % blocks * RANDOM_BLOCK as u64;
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
    fn a_health_log_says_how_worn_the_drive_is() {
        assert_eq!(std::mem::size_of::<NvmeCommand>(), 72);
        assert_eq!(NVME_IOCTL_ADMIN_CMD, 0xc048_4e41);
        let mut log = [0u8; HEALTH_LOG_BYTES];
        log[3] = 100;
        log[4] = 10;
        log[5] = 7;
        // 40 000 000 data units written: 20.48 TB; 1234 hours.
        log[48..52].copy_from_slice(&40_000_000u32.to_le_bytes());
        log[32..36].copy_from_slice(&80_000_000u32.to_le_bytes());
        log[128..130].copy_from_slice(&1234u16.to_le_bytes());
        let worn = parse_health(&log);
        assert_eq!(
            worn,
            Wear {
                used_percent: 7,
                spare_percent: 100,
                spare_threshold_percent: 10,
                written_bytes: 20_480_000_000_000,
                read_bytes: 40_960_000_000_000,
                power_on_hours: 1234,
                critical_warning: 0,
            }
        );
        assert!(wear("sda").unwrap_err().contains("NVMe"));
    }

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

    #[test]
    fn a_place_of_copies_is_read_through_its_largest_file_and_drives_together() {
        let dir = std::env::temp_dir().join(format!("ares-drive-copies-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir = std::fs::canonicalize(&dir).unwrap();
        let (small, large) = (dir.join("a.gguf"), dir.join("b.gguf"));
        std::fs::write(&small, vec![1u8; 1 << 20]).unwrap();
        std::fs::write(&large, vec![2u8; 4 << 20]).unwrap();
        std::fs::write(dir.join("c.txt"), vec![3u8; 5 << 20]).unwrap();
        let (by_dir, by_file) = (place_of_copy(&dir), place_of_copy(&small));
        let both = together(&[small.clone(), large.clone()], 4 << 20);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(by_dir, (dir.clone(), Some(large)));
        assert_eq!(by_file, (dir, Some(small)));
        let both = both.unwrap();
        assert_eq!((both.bytes, both.threads), (8 << 20, 2 * RANDOM_THREADS));
        assert!(both.bytes_per_second > 0.0);
    }

    #[test]
    fn the_drive_rate_of_a_load_is_the_fastest_of_its_rounds() {
        let dir = std::env::temp_dir().join(format!("ares-drive-rounds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.bin");
        std::fs::write(&file, vec![7u8; 8 << 20]).unwrap();
        // One read of 1 MiB from each of the four threads a round.
        let rate = random_rate(&file, 4 << 20, 3);
        let one = random_rate(&file, 4 << 20, 1);
        std::fs::remove_dir_all(&dir).unwrap();
        let (rate, one) = (rate.unwrap(), one.unwrap());
        assert_eq!((rate.rounds, rate.fastest.bytes), (3, 4 << 20));
        assert!(rate.fastest.bytes_per_second >= rate.slowest && rate.slowest > 0.0, "{rate:?}");
        assert_eq!((one.rounds, one.slowest), (1, one.fastest.bytes_per_second));
    }
}
