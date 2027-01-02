//! Files with several copies: what is checked at open, that reads return the
//! file's bytes whichever copy serves them, mirrors of a GGUF model, and, when
//! a directory on a second drive is given, that both drives carry the reads.
//!
//! ```sh
//! ARES_TEST_SECOND_DRIVE=/mnt/other/tmp cargo test -p ares-io --test copies -- --nocapture
//! ```
//!
//! The directory must be on another drive than the build directory. The test
//! writes 64 MiB there and removes it again.

mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ares_gguf::{Gguf, GgufBuilder};
use ares_io::{
    Class, Config, Copier, CopierConfig, CopyOrder, DriveId, Error, FileId, ModelCopies, NoOwnCopy,
    Reader,
};
use common::*;

fn scratch(tag: &str) -> TestDir {
    TestDir::new(Path::new(env!("CARGO_TARGET_TMPDIR")), "target dir", tag)
}

/// Takes the completions of `keys`, in that order.
fn finish(reader: &Reader, keys: &[u64]) -> Vec<ares_io::Completion> {
    let wait = |key: &u64| reader.wait(*key, Duration::from_secs(60)).unwrap().expect("in time");
    keys.iter().map(wait).collect()
}

#[test]
fn copies_on_one_drive_count_as_one_drive_and_reads_return_the_bytes() {
    let dir = scratch("same-drive");
    let data = pattern(3 * 1024 * 1024 + 777, 11);
    let a = dir.file("a.bin", &data);
    let b = dir.file("b.bin", &data);
    let other = dir.file("other.bin", &pattern(50_000, 12));

    let reader =
        Reader::open_copies(&[vec![a.clone(), b.clone()], vec![other]], Config::default()).unwrap();
    assert_eq!(reader.drives().len(), 1, "{:?}", reader.drives());
    let files = reader.files();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].path, a);
    assert_eq!(files[0].size, data.len() as u64);
    let paths: Vec<&PathBuf> = files[0].copies.iter().map(|c| &c.path).collect();
    assert_eq!(paths, [&a, &b]);
    assert!(files[0].copies.iter().all(|c| c.drive == DriveId(0)));
    assert_eq!(files[1].copies.len(), 1);

    let ranges = [(0u64, 100usize), (4090, 9000), (1 << 20, 1 << 20), (data.len() as u64 - 5, 5)];
    for (key, (offset, len)) in ranges.iter().enumerate() {
        reader.submit(read(&reader, key as u64, Class::Demand, *offset, *len)).unwrap();
    }
    let keys: Vec<u64> = (0..ranges.len() as u64).collect();
    for (done, (offset, len)) in finish(&reader, &keys).iter().zip(ranges) {
        assert!(done.result.is_ok(), "{:?}", done.result);
        assert_eq!(done.data(), &data[offset as usize..offset as usize + len]);
    }
    let stats = reader.drive_stats();
    assert_eq!(stats.len(), 1);
    assert!(stats[0].chunks >= 4 && stats[0].bytes >= (1 << 20));
}

#[test]
fn copies_that_are_not_the_same_bytes_are_refused_at_open() {
    let dir = scratch("differ");
    // Larger than what is compared whole, so that the samples are spread.
    let data = pattern(3 * 1024 * 1024 + 4321, 21);
    let good = dir.file("good.bin", &data);

    let short = dir.file("short.bin", &data[..data.len() - 1]);
    match Reader::open_copies(&[[&good, &short]], Config::default()) {
        Err(Error::CopySize { path, size, other, other_size }) => {
            assert_eq!((path, other), (good.clone(), short));
            assert_eq!((size, other_size), (data.len() as u64, data.len() as u64 - 1));
        }
        other => panic!("expected the sizes to be refused, got {other:?}"),
    }

    // A flipped byte at the start, at the end, and in the middle sample.
    let middle = 8 * ((data.len() as u64 - 65536) / 15) + 100;
    for at in [0u64, data.len() as u64 - 1, middle] {
        let mut changed = data.clone();
        changed[at as usize] ^= 0x40;
        let bad = dir.file("bad.bin", &changed);
        match Reader::open_copies(&[[&good, &bad]], Config::default()) {
            Err(Error::CopyDiffers { path, other, offset }) => {
                assert_eq!((path, other, offset), (good.clone(), bad, at));
            }
            other => panic!("expected the byte at {at} to be found, got {other:?}"),
        }
    }

    // A small file is compared whole.
    let small = pattern(200_000, 22);
    let small_path = dir.file("small.bin", &small);
    let mut changed = small.clone();
    changed[123_456] ^= 1;
    let small_bad = dir.file("small-bad.bin", &changed);
    assert!(matches!(
        Reader::open_copies(&[[&small_path, &small_bad]], Config::default()),
        Err(Error::CopyDiffers { offset: 123_456, .. })
    ));

    // A file needs at least one copy, and a copy that does not exist is named.
    let none: [Vec<PathBuf>; 2] = [vec![good.clone()], vec![]];
    assert!(matches!(Reader::open_copies(&none, Config::default()), Err(Error::NoCopies(1))));
    let missing = dir.path.join("missing.bin");
    match Reader::open_copies(&[[&good, &missing]], Config::default()) {
        Err(Error::Open { path, .. }) => assert_eq!(path, missing),
        other => panic!("expected the missing copy to be named, got {other:?}"),
    }
}

/// A model of one or two files in `dir`; returns the path of its first part.
fn write_model(dir: &TestDir, split: bool) -> PathBuf {
    let head = |count: u16| {
        GgufBuilder::new().str("general.architecture", "test").u16("split.count", count)
    };
    let values: Vec<f32> = (0..4096).map(|i| i as f32).collect();
    if !split {
        return dir.file("model.gguf", &head(1).tensor_f32("a.weight", &[64, 64], &values).build());
    }
    let first = head(2).tensor_f32("a.weight", &[64, 64], &values);
    let second = GgufBuilder::new().tensor_f32("b.weight", &[64, 64], &values);
    let path = dir.file("model-00001-of-00002.gguf", &first.build());
    dir.file("model-00002-of-00002.gguf", &second.build());
    path
}

fn copy_into(from: &Path, to: &Path) {
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
    }
}

#[test]
fn a_gguf_model_is_opened_with_its_copies() {
    for split in [false, true] {
        let dir = scratch("gguf");
        let mirror = scratch("gguf-mirror");
        let model = write_model(&dir, split);
        copy_into(&dir.path, &mirror.path);
        let gguf = Gguf::open(&model).unwrap();
        let parts = if split { 2 } else { 1 };
        assert_eq!(gguf.n_parts(), parts);

        // Without copies every part has its one copy.
        let plain = Reader::open_gguf(&gguf, Config::default()).unwrap();
        assert!(plain.files().iter().all(|f| f.copies.len() == 1));
        drop(plain);

        // A directory holds the copies under the parts' file names.
        let copies = ModelCopies::find(&gguf, &[&mirror.path]).unwrap();
        assert!(!copies.is_empty() && copies.missing().is_empty());
        let reader = Reader::open_gguf_copies(&gguf, &copies, &[], Config::default()).unwrap();
        assert_eq!(reader.files().len(), parts);
        for (part, file) in reader.files().iter().enumerate() {
            let original = gguf.path(part as u16);
            assert_eq!(file.path, original);
            assert_eq!(file.copies.len(), 2);
            assert_eq!(file.copies[1].path, mirror.path.join(original.file_name().unwrap()));
        }
        // A tensor of the last part reads back through the reader.
        let name = if split { "b.weight" } else { "a.weight" };
        let tensor = gguf.tensor(name).expect("the tensor exists");
        let file = FileId(tensor.part);
        let mut read = read(&reader, 1, Class::Demand, tensor.offset, tensor.size as usize);
        read.file = file;
        read.buffer = buffer_for(&reader, file, tensor.offset, tensor.size as usize);
        reader.submit(read).unwrap();
        let done = &finish(&reader, &[1])[0];
        assert!(done.result.is_ok(), "{:?}", done.result);
        assert_eq!(done.data(), gguf.data(tensor));
        drop(reader);

        // The path of one copy stands for its directory, as the model's own path does.
        let copy = mirror.path.join(model.file_name().unwrap());
        let by_file = ModelCopies::find(&gguf, &[&copy]).unwrap();
        for part in 0..parts {
            assert_eq!(by_file.of_part(part), copies.of_part(part));
        }

        // Both lie on one drive here: the copies are left out, each by name.
        let mut same = copies.clone();
        let left_out = same.on_other_drives(&gguf).unwrap();
        assert_eq!(left_out.len(), parts);
        assert_eq!(left_out[0].path, copy);
        assert_eq!(left_out[0].beside, model);
        assert!(same.is_empty());

        // A place that is not there is refused: a drive that is not mounted looks like that, and
        // Ares would fill the one under it.
        let empty = scratch("gguf-empty");
        let nothing = empty.path.join("nothing");
        match ModelCopies::find(&gguf, &[&nothing]) {
            Err(Error::Copies { place, .. }) => assert_eq!(place, nothing),
            other => panic!("expected the place to be named, got {other:?}"),
        }
        // In a directory without a copy Ares makes its own, but not on the model's own drive.
        let mut copies = ModelCopies::find(&gguf, &[&empty.path]).unwrap();
        assert!(copies.is_empty());
        let left_out = copies.make_own(&gguf, &[(0, 0..4096)]).unwrap();
        match left_out.as_slice() {
            [NoOwnCopy::SameDrive(left)] => {
                assert_eq!((&left.path, left.beside.as_path()), (&empty.path, gguf.path(0)));
            }
            other => panic!("expected the directory to be left out, got {other:?}"),
        }
        assert!(copies.is_empty());
        assert_eq!(std::fs::read_dir(&empty.path).unwrap().count(), 0);
    }
}

#[test]
fn a_copy_under_any_name_serves_a_model_of_one_file_only() {
    for split in [false, true] {
        let (dir, mirror) = (scratch("gguf-name"), scratch("gguf-name-mirror"));
        let model = write_model(&dir, split);
        let other = mirror.path.join("backup.gguf");
        std::fs::copy(&model, &other).unwrap();
        let gguf = Gguf::open(&model).unwrap();
        match ModelCopies::find(&gguf, &[&other]) {
            Ok(copies) => assert!(!split && copies.of_part(0) == [other]),
            Err(Error::Copies { place, .. }) => assert!(split && place == other),
            Err(other) => panic!("unexpected {other:?}"),
        }
    }
}

#[test]
fn the_file_of_another_table_does_not_count_as_a_file_of_the_model() {
    let (dir, mirror) = (scratch("gguf-table"), scratch("gguf-table-mirror"));
    let model = write_model(&dir, false);
    let values: Vec<f32> = (0..4096).map(|i| i as f32).collect();
    let table = GgufBuilder::new().tensor_f32("b.weight", &[64, 64], &values).build();
    let table = dir.file("table.gguf", &table);
    let gguf = Gguf::open_replacing(&model, &table, &["b.weight"]).unwrap();
    assert_eq!(gguf.n_parts(), 2);
    let (backup, tables) = (mirror.path.join("backup.gguf"), mirror.path.join("table.gguf"));
    std::fs::copy(&model, &backup).unwrap();
    std::fs::copy(&table, &tables).unwrap();
    let copies = ModelCopies::find(&gguf, &[&backup]).unwrap();
    assert_eq!(copies.of_part(0), std::slice::from_ref(&backup));
    assert!(copies.of_part(1).is_empty());
    // The table's own copy is found by its name.
    let both = ModelCopies::find(&gguf, &[&backup, &tables]).unwrap();
    assert_eq!((both.of_part(0), both.of_part(1)), (&[backup][..], &[tables][..]));
}

#[test]
fn a_copy_of_the_full_size_with_a_missing_stretch_is_refused() {
    let (dir, mirror) = (scratch("gguf-gap"), scratch("gguf-gap-mirror"));
    let values: Vec<f32> = (0..8 << 20).map(|i| i as f32 + 1.0).collect();
    let model = GgufBuilder::new()
        .str("general.architecture", "test")
        .tensor_f32("a.weight", &[1024, 8192], &values)
        .build();
    let path = dir.file("model.gguf", &model);
    let gguf = Gguf::open(&path).unwrap();
    // 100 KiB of 32 MiB, between two of the 16 large samples.
    let mut gap = model.clone();
    let from = gap.len() / 15 * 3 + (700 << 10);
    gap[from..from + (100 << 10)].fill(0);
    let copy = mirror.file("model.gguf", &gap);
    match ModelCopies::find(&gguf, &[&copy]) {
        Err(Error::CopyDiffers { other, offset, .. }) => {
            assert_eq!(other, copy);
            assert!((from..from + (100 << 10)).contains(&(offset as usize)), "{offset}");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn a_place_may_hold_some_of_the_files_and_every_file_may_have_several_copies() {
    let (dir, one, two) = (scratch("gguf-some"), scratch("gguf-one"), scratch("gguf-two"));
    let model = write_model(&dir, true);
    copy_into(&dir.path, &one.path);
    let second = "model-00002-of-00002.gguf";
    std::fs::copy(dir.path.join(second), two.path.join(second)).unwrap();
    let gguf = Gguf::open(&model).unwrap();
    let only = ModelCopies::find(&gguf, &[&two.path]).unwrap();
    assert_eq!(only.missing(), [0]);
    let copies = ModelCopies::find(&gguf, &[&one.path, &two.path]).unwrap();
    assert!(copies.missing().is_empty());
    let extra = dir.file("more.bin", &pattern(5000, 3));
    let reader = Reader::open_gguf_copies(&gguf, &copies, &[&extra], Config::default()).unwrap();
    let counts: Vec<usize> = reader.files().iter().map(|f| f.copies.len()).collect();
    assert_eq!(counts, [2, 3, 1]);
}

#[test]
fn a_file_that_is_no_copy_of_the_part_is_refused_by_name() {
    let (dir, mirror) = (scratch("gguf-not"), scratch("gguf-not-mirror"));
    let model = write_model(&dir, false);
    let gguf = Gguf::open(&model).unwrap();
    let good = std::fs::read(&model).unwrap();
    let data = gguf.tensor("a.weight").unwrap().offset as usize;
    let copy = mirror.path.join("model.gguf");
    let refused = |bytes: &[u8]| {
        std::fs::write(&copy, bytes).unwrap();
        ModelCopies::find(&gguf, &[&mirror.path]).unwrap_err()
    };
    // A tensor of another name, so another header of the same size.
    let name = good.windows(8).position(|w| w == b"a.weight").unwrap();
    let mut renamed = good.clone();
    renamed[name] = b'b';
    match refused(&renamed) {
        Error::CopyHeader { other, offset, .. } => {
            assert_eq!((other, offset), (copy.clone(), name as u64));
        }
        other => panic!("unexpected {other:?}"),
    }
    // The same header, other weights.
    let mut weights = good.clone();
    weights[data + 100] ^= 1;
    match refused(&weights) {
        Error::CopyDiffers { other, offset, .. } => {
            assert_eq!((other, offset), (copy.clone(), data as u64 + 100));
        }
        other => panic!("unexpected {other:?}"),
    }
    // Half written.
    match refused(&good[..good.len() / 2]) {
        Error::CopySize { other, .. } => assert_eq!(other, copy),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn a_copy_cut_after_the_open_is_dropped_and_its_reads_come_from_the_others() {
    let (dir, mirror) = (scratch("cut"), scratch("cut-mirror"));
    let data = pattern(4 << 20, 11);
    let paths =
        [dir.file("a.bin", &data), mirror.file("b.bin", &data), mirror.file("c.bin", &data)];
    let reader = Reader::open_copies(&[&paths], Config::default()).unwrap();
    assert!(reader.dropped_copies().is_empty());
    // The model's own file goes: the copies carry on.
    std::fs::OpenOptions::new().write(true).open(&paths[0]).unwrap().set_len(4096).unwrap();
    let len = 64 * 1024;
    for key in 0..60u64 {
        let offset = 8192 + key * len as u64;
        reader.submit(read(&reader, key, Class::Demand, offset, len)).unwrap();
        let done = &finish(&reader, &[key])[0];
        assert!(done.result.is_ok(), "{:?}", done.result);
        assert_eq!(done.data(), &data[offset as usize..offset as usize + len]);
    }
    let dropped = reader.dropped_copies();
    assert_eq!(dropped.len(), 1, "{dropped:?}");
    assert_eq!(dropped[0].path, paths[0]);
}

#[test]
fn two_drives_both_carry_the_reads_of_a_mirrored_file() {
    let Some(second) = std::env::var_os("ARES_TEST_SECOND_DRIVE") else {
        report("skipped: set ARES_TEST_SECOND_DRIVE=<directory on another drive> to run");
        return;
    };
    let here = scratch("two-drives");
    let there = TestDir::new(Path::new(&second), "second drive", "two-drives");
    let size = 64 * 1024 * 1024;
    let data = pattern(size, 31);
    let a = here.file("mirrored.bin", &data);
    let b = there.file("mirrored.bin", &data);

    let reader = Reader::open_copies(&[[&a, &b]], Config::default()).unwrap();
    let drives = reader.drives();
    assert_eq!(
        drives.len(),
        2,
        "{} is on the same drive as the build directory: {drives:?}",
        there.path.display()
    );
    report(&format!("two drives: {} and {}", drives[0].name, drives[1].name));
    assert!(reader.all_direct(), "both copies should be read directly: {:?}", reader.files());

    // Reads of 256 KiB all over the file, three rounds. Each round is queued
    // whole before any of it starts, so both drives are filled to their depth.
    let len = 256 * 1024;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let started = Instant::now();
    let mut total = 0u64;
    for round in 0..3u64 {
        let offsets: Vec<u64> = (0..256).map(|_| next() % (size - len) as u64).collect();
        let keys: Vec<u64> = (0..offsets.len() as u64).map(|k| round * 1000 + k).collect();
        let hold = reader.hold();
        for (key, offset) in keys.iter().zip(&offsets) {
            reader.submit(read(&reader, *key, Class::Demand, *offset, len)).unwrap();
        }
        drop(hold);
        for (done, offset) in finish(&reader, &keys).iter().zip(&offsets) {
            assert!(done.result.is_ok(), "{:?}", done.result);
            assert_eq!(done.data(), &data[*offset as usize..*offset as usize + len]);
            total += len as u64;
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let stats = reader.drive_stats();
    for (drive, s) in drives.iter().zip(&stats) {
        report(&format!(
            "  {}: {} chunks, {} MiB, peak {} in flight, {} us per MiB and chunk under load",
            drive.name,
            s.chunks,
            s.bytes >> 20,
            s.peak_in_flight,
            s.shared_ns_per_mib / 1000
        ));
    }
    report(&format!("  {:.0} MiB/s over both", total as f64 / seconds / (1 << 20) as f64));
    let delivered: u64 = stats.iter().map(|s| s.bytes).sum();
    assert!(delivered >= total);
    let depth = Config::default().queue_depth;
    for (drive, s) in drives.iter().zip(&stats) {
        assert_eq!(s.peak_in_flight, depth, "{} was not filled to its depth", drive.name);
        assert!(s.bytes > 0 && s.shared_ns_per_mib > 0, "{} delivered nothing", drive.name);
    }
}

/// Reads of every length, as an expert's matrices and the last pieces of guesses are: the short
/// ones must not make either drive look slow for good, which left a model's second drive idle.
#[test]
fn two_drives_go_on_sharing_reads_of_every_length() {
    let Some(second) = std::env::var_os("ARES_TEST_SECOND_DRIVE") else {
        report("skipped: set ARES_TEST_SECOND_DRIVE=<directory on another drive> to run");
        return;
    };
    let here = scratch("two-drives-lengths");
    let there = TestDir::new(Path::new(&second), "second drive", "two-drives-lengths");
    let data = pattern(256 << 20, 37);
    let paths = [here.file("mirrored.bin", &data), there.file("mirrored.bin", &data)];
    let reader = Reader::open_copies(&[&paths], Config::default()).unwrap();
    let mut before = reader.drive_stats();
    for (burst, guesses, rounds) in [(24, 4, 40), (300, 0, 8), (40, 0, 40), (300, 20, 8)] {
        for round in 0..rounds {
            let keys: Vec<u64> = (0..burst).collect();
            for key in &keys {
                let class = if *key < guesses { Class::Prefetch } else { Class::Demand };
                let len = [4000, 1_600_000, 1_070_000][(key % 3) as usize];
                let offset = ((key + round * burst) * 7919 % 250) << 20;
                reader.submit(read(&reader, *key, class, offset, len)).unwrap();
            }
            assert!(finish(&reader, &keys).iter().all(|done| done.result.is_ok()));
        }
        // What a drive gave while it was asked says what it can take on, whatever else runs on
        // the machine: each has to get a good part of that share of the reads.
        let now = reader.drive_stats();
        let of = |n: usize| {
            let (now, before) = (now[n], before[n]);
            let bytes = (now.bytes - before.bytes) as f64;
            (bytes, bytes / (now.busy - before.busy).as_secs_f64().max(1e-9))
        };
        let (all, rates) = (of(0).0 + of(1).0, of(0).1 + of(1).1);
        report(&format!("  {burst} at once, {guesses} guesses: {:.0} MiB", all / 1048576.0));
        for (n, drive) in reader.drives().iter().enumerate() {
            let (share, fair) = (of(n).0 / all, of(n).1 / rates);
            let (got, could) = (100.0 * share, 100.0 * fair);
            report(&format!("    {}: {got:.0} %, by its rate {could:.0} %", drive.name));
            assert!(share > fair / 3.0, "{} was left out: {now:?}", drive.name);
        }
        before = now;
    }
}

/// Ares's own copy on a second drive: it grows while the reader reads, and then both drives carry
/// the reads.
#[test]
fn a_copy_ares_makes_on_a_second_drive_carries_reads_once_it_is_there() {
    let Some(second) = std::env::var_os("ARES_TEST_SECOND_DRIVE") else {
        report("skipped: set ARES_TEST_SECOND_DRIVE=<directory on another drive> to run");
        return;
    };
    let second = TestDir::new(Path::new(&second), "second drive", "own-second");
    let dir = scratch("own-second");
    // Bits that no filesystem compresses: it would read them through the page cache.
    let bits = |i: u32| i.wrapping_mul(0x9E37_79B9).rotate_left(i % 31) ^ i.wrapping_mul(i);
    let values: Vec<f32> = (0..16 << 20).map(|i| f32::from_bits(bits(i))).collect();
    let model = GgufBuilder::new()
        .str("general.architecture", "test")
        .tensor_f32("a.weight", &[1024, 16384], &values)
        .build();
    let gguf = Gguf::open(dir.file("model.gguf", &model)).unwrap();
    let tensor = gguf.tensor("a.weight").unwrap();
    let wanted = tensor.offset..tensor.offset + tensor.size;
    let mut copies = ModelCopies::find(&gguf, &[&second.path]).unwrap();
    assert_eq!(copies.make_own(&gguf, &[(0, wanted.clone())]).unwrap(), []);
    let reader = Reader::open_gguf_copies(&gguf, &copies, &[], Config::default()).unwrap();
    assert_eq!(reader.drives().len(), 2);
    let read_all = || {
        let keys: Vec<u64> = (0..32).collect();
        for key in &keys {
            let at = wanted.start + key * (2 << 20);
            reader.submit(read(&reader, *key, Class::Demand, at, 2 << 20)).unwrap();
        }
        for (key, done) in keys.iter().zip(finish(&reader, &keys)) {
            let at = (wanted.start + key * (2 << 20)) as usize;
            assert!(done.data() == &model[at..at + (2 << 20)], "read {key}");
        }
    };
    read_all();
    assert_eq!(reader.drive_stats()[1].chunks, 0, "nothing is there yet");
    let order = CopyOrder { ranges: Box::new(Vec::new), steps: Box::new(|| 0) };
    let config = CopierConfig { margin: Some(0), share: 1.0 };
    let news = Box::new(|news| report(&format!("{news:?}")));
    let copier = Copier::start(&copies, vec![reader.activity()], order, config, news).unwrap();
    let copier = copier.expect("something to copy");
    while !copier.is_finished() {
        read_all();
    }
    let (_, own) = copies.own().next().unwrap();
    assert!(own.is_complete());
    // While the copy was written its drive was slow to read: it is tried again after a while.
    let before = reader.drive_stats()[1].bytes;
    let rounds = 10;
    for _ in 0..rounds {
        std::thread::sleep(Duration::from_millis(500));
        read_all();
    }
    let gave = reader.drive_stats()[1].bytes - before;
    let share = gave as f64 / (rounds * (64 << 20)) as f64;
    report(&format!("the second drive gave {:.0} % of the last reads", share * 100.0));
    assert!(share > 0.05, "{share}");
}
