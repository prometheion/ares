//! The copies that Ares makes itself, on made-up models: what a stop, a crash, a changed model, a
//! full drive and a wrong byte leave, and that no read ever sees a byte that is not the model's.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ares_gguf::{Gguf, GgufBuilder};

use crate::copier::Faults;
use crate::own::{LOCK_WAIT, OwnCopy, PIECE, faults};
use crate::{
    Buffer, Class, Config, Copier, CopierConfig, CopyNews, CopyOrder, ExpertRange, FileId,
    ModelCopies, Read, Reader,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        Self::at(std::env::temp_dir(), tag)
    }

    fn at(dir: impl AsRef<Path>, tag: &str) -> Self {
        let dir = dir.as_ref().join(format!("ares-io-own-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("copy")).unwrap();
        Self(dir)
    }

    fn copy(&self) -> PathBuf {
        self.0.join("copy")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const EXPERTS: &str = "blk.0.ffn_up_exps.weight";

/// A model of 3 MiB that stays where it is and 16 MiB of experts, all bytes by `seed`, which does
/// not end on a block.
fn write_model(path: &Path, seed: u32) -> Gguf {
    let values = |n: u32, seed: u32| -> Vec<f32> {
        (0..n).map(|i| f32::from_bits(i.wrapping_mul(2_654_435_761) ^ seed | 1)).collect()
    };
    let bytes = GgufBuilder::new()
        .str("general.architecture", "test")
        .tensor_f32("dense.weight", &[1024, 768], &values(3 << 18, seed))
        .tensor_f32(EXPERTS, &[1024, 1025, 4], &values(4100 << 10, !seed))
        .build();
    std::fs::write(path, bytes).unwrap();
    Gguf::open(path).unwrap()
}

fn experts(gguf: &Gguf) -> Range<u64> {
    let tensor = gguf.tensor(EXPERTS).unwrap();
    tensor.offset..tensor.offset + tensor.size
}

fn open(gguf: &Gguf, dir: &Path) -> Result<Arc<OwnCopy>, String> {
    open_by(gguf, dir, Instant::now() + LOCK_WAIT)
}

fn open_by(gguf: &Gguf, dir: &Path, deadline: Instant) -> Result<Arc<OwnCopy>, String> {
    OwnCopy::open(gguf, 0, dir, &[experts(gguf)], deadline)
}

fn copies_of(own: &Arc<OwnCopy>) -> ModelCopies {
    ModelCopies::with_own(vec![vec![Arc::clone(own)]])
}

type Said = Arc<Mutex<Vec<CopyNews>>>;

/// Starts the copying of `own`, the last expert of four first.
fn start(own: &Arc<OwnCopy>, experts: Range<u64>, faults: Faults) -> (Copier, Said) {
    let quarter = (experts.end - experts.start) / 4;
    let ranges = move || {
        let of = |n| ExpertRange {
            file: FileId(0),
            offset: experts.start + n * quarter,
            len: quarter as usize,
        };
        vec![of(3), of(1)]
    };
    let order = CopyOrder { ranges: Box::new(ranges), steps: Box::new(|| 0) };
    let said = Said::default();
    let news = Arc::clone(&said);
    let config = CopierConfig { margin: Some(0), faults, ..CopierConfig::default() };
    let copier = Copier::start(
        &copies_of(own),
        Vec::new(),
        order,
        config,
        Box::new(move |said| news.lock().unwrap().push(said)),
    );
    (copier.unwrap().expect("something to copy"), said)
}

fn finish(copier: &Copier) {
    let begun = Instant::now();
    while !copier.is_finished() {
        assert!(begun.elapsed() < Duration::from_secs(60), "the copying does not end");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn copy_all(own: &Arc<OwnCopy>, experts: Range<u64>) -> Vec<CopyNews> {
    let (copier, said) = start(own, experts, Faults::default());
    finish(&copier);
    assert!(own.is_complete(), "{said:?}");
    drop(copier);
    Arc::into_inner(said).unwrap().into_inner().unwrap()
}

/// The ready pieces of `own` are the model's bytes; how many bytes that is.
fn check_ready(own: &OwnCopy, model: &Path) -> u64 {
    let (model, copy) = (std::fs::read(model).unwrap(), std::fs::read(own.path()).unwrap());
    assert_eq!(model.len(), copy.len());
    let mut ready = 0;
    for (at, (a, b)) in model.chunks(PIECE as usize).zip(copy.chunks(PIECE as usize)).enumerate() {
        if own.covers(at as u64 * PIECE, a.len()) {
            assert!(a == b, "piece {at} is ready and wrong");
            ready += a.len() as u64;
        }
    }
    assert_eq!(ready, own.ready());
    ready
}

#[test]
fn a_copy_holds_what_is_read_and_is_found_again() {
    let dir = Scratch::new("again");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 1);
    let own = open(&gguf, &dir.copy()).unwrap();
    assert_eq!(own.ready(), 0);
    assert!(own.wanted() >= 16 << 20 && own.wanted() < 17 << 20, "{}", own.wanted());
    let said = copy_all(&own, experts(&gguf));
    assert!(matches!(said.last(), Some(CopyNews::Done { .. })), "{said:?}");
    assert_eq!(check_ready(&own, &model), own.wanted());
    // The weights that stay on the devices are not there: the file has holes.
    assert!(!own.covers(4096, 4096));
    assert!(own.covers(experts(&gguf).start, 4096));
    drop(own);

    // At the next load everything counts at once: nobody wrote to the copy since.
    let own = open(&gguf, &dir.copy()).unwrap();
    assert!(own.is_complete());
    let nothing = CopyOrder { ranges: Box::new(Vec::new), steps: Box::new(|| 0) };
    let config = CopierConfig::default();
    let copier =
        Copier::start(&copies_of(&own), Vec::new(), nothing, config, Box::new(|_| ())).unwrap();
    assert!(copier.expect("it watches the copy").is_finished());
}

#[test]
fn a_crash_in_the_middle_of_a_range_leaves_a_copy_that_goes_on() {
    let dir = Scratch::new("crash");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 2);
    // The crash comes in the first batch of 4 MiB and in the third.
    for die_after in [1 << 20, 9 << 20] {
        let own = open(&gguf, &dir.copy()).unwrap();
        let before = own.ready();
        let faults = Faults { die_after: Some(die_after), ..Faults::default() };
        let (copier, _) = start(&own, experts(&gguf), faults);
        finish(&copier);
        drop(copier);
        assert!(!own.is_complete());
        check_ready(&own, &model);
        drop(own);
        // What was half written is not taken for written.
        let own = open(&gguf, &dir.copy()).unwrap();
        assert!(own.ready() <= before);
        check_ready(&own, &model);
    }
    // A crash after the record had something: every piece of it is compared before it counts.
    let own = open(&gguf, &dir.copy()).unwrap();
    let (copier, _) =
        start(&own, experts(&gguf), Faults { full_after: Some(9 << 20), ..Faults::default() });
    finish(&copier);
    drop(copier);
    let some = own.ready();
    assert!(some >= 4 << 20 && some < own.wanted(), "{some}");
    drop(own);
    let own = open(&gguf, &dir.copy()).unwrap();
    assert_eq!(own.ready(), some);
    let (copier, _) =
        start(&own, experts(&gguf), Faults { die_after: Some(0), ..Faults::default() });
    finish(&copier);
    drop(copier);
    drop(own);
    let own = open(&gguf, &dir.copy()).unwrap();
    assert_eq!(own.ready(), 0, "the copy was written to after its record");
    let said = copy_all(&own, experts(&gguf));
    let compared = CopyNews::Compared { path: own.path().to_owned(), right: some, wrong: 0 };
    assert!(said.contains(&compared), "{said:?}");
    assert_eq!(check_ready(&own, &model), own.wanted());
}

#[test]
fn a_changed_model_makes_the_copy_void() {
    let dir = Scratch::new("changed");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 3);
    let own = open(&gguf, &dir.copy()).unwrap();
    copy_all(&own, experts(&gguf));
    drop((own, gguf));
    // Other values of the same size and header.
    let gguf = write_model(&model, 4);
    let own = open(&gguf, &dir.copy()).unwrap();
    assert_eq!(own.ready(), 0);
    copy_all(&own, experts(&gguf));
    assert_eq!(check_ready(&own, &model), own.wanted());
    drop((own, gguf));

    // One that changes while it is copied ends the copying.
    let gguf = write_model(&model, 5);
    let own = open(&gguf, &dir.copy()).unwrap();
    write_model(&model, 6);
    let (copier, said) = start(&own, experts(&gguf), Faults::default());
    finish(&copier);
    assert_eq!(own.ready(), 0);
    let said = said.lock().unwrap();
    assert!(matches!(said.last(), Some(CopyNews::Stopped { why, .. }) if why.contains("changed")));
}

#[test]
fn a_full_drive_ends_the_copying_and_what_is_there_is_used() {
    let dir = Scratch::new("full");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 7);
    let own = open(&gguf, &dir.copy()).unwrap();
    let (copier, said) =
        start(&own, experts(&gguf), Faults { full_after: Some(9 << 20), ..Faults::default() });
    finish(&copier);
    let ready = check_ready(&own, &model);
    assert!(ready > 0 && ready < own.wanted(), "{ready}");
    let said = said.lock().unwrap().clone();
    assert!(
        matches!(said.last(), Some(CopyNews::Stopped { why, .. }) if why.contains("full")),
        "{said:?}"
    );
    drop((copier, own));

    // The room that stays free is looked at before anything is written.
    let other = Scratch::new("margin");
    let own = open(&gguf, &other.copy()).unwrap();
    let order = CopyOrder { ranges: Box::new(Vec::new), steps: Box::new(|| 0) };
    let config = CopierConfig { margin: Some(u64::MAX / 2), ..CopierConfig::default() };
    let copier = Copier::start(&copies_of(&own), Vec::new(), order, config, Box::new(|_| ()));
    finish(&copier.unwrap().unwrap());
    assert_eq!(own.ready(), 0);
    use std::os::unix::fs::MetadataExt;
    assert_eq!(own.path().metadata().unwrap().blocks(), 0);
}

#[test]
fn a_wrong_byte_is_found_before_a_read_uses_it() {
    let dir = Scratch::new("wrong");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 8);
    let piece = (experts(&gguf).start / PIECE) as usize + 5;

    // On the way to the drive: it is written once more.
    let own = open(&gguf, &dir.copy()).unwrap();
    let wrong = Faults { wrong: vec![(piece, 1)], ..Faults::default() };
    let (copier, _) = start(&own, experts(&gguf), wrong);
    finish(&copier);
    assert_eq!(check_ready(&own, &model), own.wanted());
    drop((copier, own));

    // Later, by another program.
    let path = dir.copy().join("model.gguf.ares-copy");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[piece * PIECE as usize + 77] ^= 1;
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    std::os::unix::fs::FileExt::write_all_at(&file, &bytes, 0).unwrap();
    drop(file);
    let own = open(&gguf, &dir.copy()).unwrap();
    assert_eq!(own.ready(), 0);
    let said = copy_all(&own, experts(&gguf));
    let path = own.path().to_owned();
    let (right, wrong) = (own.wanted() - PIECE, PIECE);
    assert!(said.contains(&CopyNews::Compared { path, right, wrong }), "{said:?}");
    assert_eq!(check_ready(&own, &model), own.wanted());
    drop(own);

    // A drive that never gives back what was written is given up.
    let other = Scratch::new("wrong-always");
    let own = open(&gguf, &other.copy()).unwrap();
    let wrong = Faults { wrong: vec![(piece, 9)], ..Faults::default() };
    let (copier, said) = start(&own, experts(&gguf), wrong);
    finish(&copier);
    assert!(!own.covers(piece as u64 * PIECE, 1));
    check_ready(&own, &model);
    let said = said.lock().unwrap();
    assert!(
        matches!(said.last(), Some(CopyNews::Stopped { why, .. }) if why.contains("give back"))
    );
}

#[test]
fn only_files_ares_made_are_overwritten() {
    let dir = Scratch::new("foreign");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 9);
    let copy = dir.copy().join("model.gguf.ares-copy");
    let record = dir.copy().join("model.gguf.ares-copy.record");

    std::fs::write(&copy, "mine").unwrap();
    assert!(open(&gguf, &dir.copy()).unwrap_err().contains("without its record"));
    std::fs::write(&record, "mine too").unwrap();
    assert!(open(&gguf, &dir.copy()).unwrap_err().contains("not a record of Ares"));
    assert_eq!(std::fs::read(&copy).unwrap(), b"mine");
    assert_eq!(std::fs::read(&record).unwrap(), b"mine too");
    std::fs::remove_file(&copy).unwrap();
    std::fs::remove_file(&record).unwrap();

    // The copy of another model of the same name stays while that model is there.
    let own = open(&gguf, &dir.copy()).unwrap();
    copy_all(&own, experts(&gguf));
    // Loads of one process share it, and one server at a time has it: another is waited for until
    // the deadline of all copies.
    assert!(Arc::ptr_eq(&own, &open(&gguf, &dir.copy()).unwrap()));
    drop(own);
    let other = std::fs::File::open(&copy).unwrap();
    other.lock().unwrap();
    let deadline = Instant::now() + Duration::from_millis(100);
    for _ in 0..3 {
        let refused = open_by(&gguf, &dir.copy(), deadline).unwrap_err();
        assert!(refused.contains("another server"), "{refused}");
    }
    assert!(deadline.elapsed() < LOCK_WAIT, "each waited by itself");
    drop(other);
    std::fs::create_dir(dir.0.join("second")).unwrap();
    let second = dir.0.join("second/model.gguf");
    let other = write_model(&second, 10);
    // At once, whether the first model is loaded in this server, in another or not at all.
    let begun = Instant::now();
    let own = open(&gguf, &dir.copy()).unwrap();
    assert!(own.is_complete());
    assert!(open(&other, &dir.copy()).unwrap_err().contains("name another directory"));
    drop(own);
    let server = std::fs::File::open(&copy).unwrap();
    server.lock().unwrap();
    assert!(open(&other, &dir.copy()).unwrap_err().contains("name another directory"));
    drop(server);
    assert!(open(&other, &dir.copy()).unwrap_err().contains("name another directory"));
    assert!(begun.elapsed() < LOCK_WAIT / 2, "{:?}", begun.elapsed());
    assert!(open(&gguf, &dir.copy()).unwrap().is_complete());
    std::fs::remove_file(&model).unwrap();
    assert_eq!(open(&other, &dir.copy()).unwrap().ready(), 0);

    // A record that was damaged is ours, and says nothing.
    let mut bytes = std::fs::read(&record).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&record, bytes).unwrap();
    assert_eq!(open(&other, &dir.copy()).unwrap().ready(), 0);
}

/// Reads over the whole model while it is copied bring the model's bytes, also where a read
/// touches pieces that are not there: the copy's holes would give zeros.
#[test]
fn reads_while_the_copy_grows_bring_the_bytes_of_the_model() {
    let dir = Scratch::new("reads");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 11);
    let bytes = std::fs::read(&model).unwrap();
    // A filesystem in memory counts as a drive of its own, so that both are asked.
    let memory = Path::new("/dev/shm").is_dir().then(|| Scratch::at("/dev/shm", "reads-copy"));
    let own = open(&gguf, &memory.as_ref().unwrap_or(&dir).copy()).unwrap();
    let reader = Reader::open_gguf_copies(&gguf, &copies_of(&own), &[], Config::default()).unwrap();
    let read_all = |class: Class| {
        let len = 700_000;
        let starts: Vec<usize> = (0..bytes.len() - len).step_by(300_001).collect();
        for (key, at) in starts.iter().enumerate() {
            let span = reader.span(FileId(0), *at as u64, len).unwrap();
            let buffer = Buffer::aligned(span.len, reader.buffer_alignment());
            let (key, offset) = (key as u64, *at as u64);
            reader.submit(Read { key, file: FileId(0), offset, len, class, buffer }).unwrap();
        }
        for (key, at) in starts.iter().enumerate() {
            let done = reader.wait(key as u64, Duration::from_secs(30)).unwrap().expect("in time");
            assert!(done.data() == &bytes[*at..at + len], "the read at {at}");
        }
    };
    read_all(Class::Demand);
    let (copier, _) = start(&own, experts(&gguf), Faults::default());
    while !copier.is_finished() {
        read_all(Class::Prefetch);
    }
    read_all(Class::Demand);
    assert!(own.is_complete());
    let gave: Vec<u64> = reader.drive_stats().iter().map(|drive| drive.chunks).collect();
    assert!(gave.len() == 1 || gave[1] > 0, "the copy was never read: {gave:?}");
}

/// While the model works the copying rests for the rest of its share, and a stop does not wait
/// for that.
#[test]
fn the_copying_takes_its_share_while_the_model_works() {
    // In memory where there is such a filesystem: a busy drive is slow without any rest.
    let memory = Path::new("/dev/shm").is_dir();
    let dir = if memory { Scratch::at("/dev/shm", "share") } else { Scratch::new("share") };
    let gguf = write_model(&dir.0.join("model.gguf"), 12);
    let own = open(&gguf, &dir.copy()).unwrap();
    let steps = AtomicU64::new(0);
    let order = CopyOrder {
        ranges: Box::new(Vec::new),
        steps: Box::new(move || steps.fetch_add(1, Ordering::Relaxed)),
    };
    let config = CopierConfig { margin: Some(0), share: 1e-6, ..CopierConfig::default() };
    let copier =
        Copier::start(&copies_of(&own), Vec::new(), order, config, Box::new(|_| ())).unwrap();
    std::thread::sleep(Duration::from_secs(1));
    assert!(!own.is_complete(), "without the rest the copy takes some 50 ms");
    let begun = Instant::now();
    drop(copier);
    // What is running is waited for, a sync among it, but not the rest of minutes after it.
    assert!(begun.elapsed() < Duration::from_secs(30), "the stop waited for the rest");
}

/// An unload does not wait for a drive that takes long to answer, and the load after it finds its
/// copy, does not wait either, and goes on with it.
#[test]
fn a_slow_drive_holds_up_neither_the_end_nor_the_next_load() {
    let dir = Scratch::new("slow");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 13);
    let slow = Duration::from_secs(3);
    // While the record is written: after the last piece.
    let own = open(&gguf, &dir.copy()).unwrap();
    let faults = Faults { slow_save: Some(slow), ..Faults::default() };
    let (copier, _) = start(&own, experts(&gguf), faults);
    while !own.is_saving() {
        std::thread::sleep(Duration::from_millis(1));
    }
    let begun = Instant::now();
    copier.stop();
    drop((copier, own));
    let own = open(&gguf, &dir.copy()).unwrap();
    assert!(begun.elapsed() < slow / 2, "{:?}", begun.elapsed());
    assert!(own.is_saving() && own.ready() > 0);
    while own.is_saving() {
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(own);
    std::fs::remove_dir_all(dir.copy()).unwrap();
    std::fs::create_dir(dir.copy()).unwrap();

    // While a batch is synced.
    let own = open(&gguf, &dir.copy()).unwrap();
    let faults = Faults { slow_sync: Some(slow), ..Faults::default() };
    let (copier, _) = start(&own, experts(&gguf), faults);
    while !own.is_written() {
        std::thread::sleep(Duration::from_millis(1));
    }
    let begun = Instant::now();
    copier.stop();
    drop((copier, own));
    let own = open(&gguf, &dir.copy()).unwrap();
    assert!(begun.elapsed() < slow / 2, "{:?}", begun.elapsed());
    let (copier, _) = start(&own, experts(&gguf), Faults::default());
    finish(&copier);
    assert!(begun.elapsed() > slow / 2, "two threads wrote the copy at once");
    assert!(own.is_complete());
    check_ready(&own, &model);
}

#[test]
fn a_model_of_the_same_size_header_and_time_is_found_by_its_bytes() {
    let dir = Scratch::new("same-time");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 14);
    let own = open(&gguf, &dir.copy()).unwrap();
    copy_all(&own, experts(&gguf));
    let all = own.ready();
    drop((own, gguf));
    let time = model.metadata().unwrap().modified().unwrap();
    let gguf = write_model(&model, 30);
    std::fs::File::options().write(true).open(&model).unwrap().set_modified(time).unwrap();
    let own = open(&gguf, &dir.copy()).unwrap();
    assert_eq!(own.ready(), 0);
    let (bytes, why) = own.take_voided().expect("it is said");
    assert!(bytes == all && why.contains("other bytes"), "{bytes} {why}");
}

#[test]
fn a_link_switched_between_two_models_leaves_the_copy_of_the_first() {
    let dir = Scratch::new("link");
    for (name, seed) in [("q4", 16), ("q8", 17)] {
        std::fs::create_dir(dir.0.join(name)).unwrap();
        write_model(&dir.0.join(name).join("model.gguf"), seed);
    }
    let link = dir.0.join("current");
    let at = |name: &str| {
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(dir.0.join(name), &link).unwrap();
        Gguf::open(link.join("model.gguf")).unwrap()
    };
    let gguf = at("q4");
    let own = open(&gguf, &dir.copy()).unwrap();
    copy_all(&own, experts(&gguf));
    drop(own);
    assert!(open(&at("q8"), &dir.copy()).unwrap_err().contains("name another directory"));
    assert!(open(&at("q4"), &dir.copy()).unwrap().is_complete());
}

#[test]
fn a_copy_of_which_a_read_failed_is_compared_at_the_next_load() {
    let dir = Scratch::new("failed");
    let gguf = write_model(&dir.0.join("model.gguf"), 18);
    let own = open(&gguf, &dir.copy()).unwrap();
    copy_all(&own, experts(&gguf));
    // Nobody looked between the failure and the unload.
    let order = CopyOrder { ranges: Box::new(Vec::new), steps: Box::new(|| 0) };
    let config = CopierConfig::default();
    let copier = Copier::start(&copies_of(&own), Vec::new(), order, config, Box::new(|_| ()));
    own.give_up();
    // A load meanwhile is told at once why it has no copy.
    let begun = Instant::now();
    assert!(open(&gguf, &dir.copy()).unwrap_err().contains("a read of the copy failed"));
    assert!(begun.elapsed() < LOCK_WAIT / 2);
    drop(copier.unwrap().expect("a whole copy is watched too"));
    drop(own);
    // The end leaves a drive that takes its time with the record to itself.
    let own = loop {
        match open(&gguf, &dir.copy()) {
            Ok(own) => break own,
            Err(why) => assert!(begun.elapsed() < Duration::from_secs(30), "{why}"),
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(own.ready(), 0);
    let said = copy_all(&own, experts(&gguf));
    assert!(said.iter().any(|s| matches!(s, CopyNews::Compared { wrong: 0, .. })), "{said:?}");
}

#[test]
fn a_filesystem_without_sparse_files_is_refused_and_left_as_it_was() {
    let dir = Scratch::new("no-holes");
    let gguf = write_model(&dir.0.join("model.gguf"), 19);
    // With room for the whole size, and without.
    for errno in [0, libc::ENOSPC, libc::EFBIG] {
        faults::NO_HOLES.set(Some(errno));
        let refused = open(&gguf, &dir.copy());
        faults::NO_HOLES.set(None);
        assert!(refused.unwrap_err().contains("sparse"), "{errno}");
        assert_eq!(std::fs::read_dir(dir.copy()).unwrap().count(), 0);
    }
}

#[test]
fn the_copy_of_a_private_model_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Scratch::new("private");
    let model = dir.0.join("model.gguf");
    let gguf = write_model(&model, 20);
    std::fs::set_permissions(&model, std::fs::Permissions::from_mode(0o400)).unwrap();
    let _own = open(&gguf, &dir.copy()).unwrap();
    for file in std::fs::read_dir(dir.copy()).unwrap() {
        assert_eq!(file.unwrap().metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }
}

#[test]
fn a_piece_of_the_model_that_cannot_be_read_does_not_cost_the_copy() {
    let dir = Scratch::new("bad-sector");
    let gguf = write_model(&dir.0.join("model.gguf"), 21);
    let own = open(&gguf, &dir.copy()).unwrap();
    copy_all(&own, experts(&gguf));
    drop(own);
    let all: Vec<u32> = (0..100).collect();
    faults::UNREADABLE.set(&all.leak()[..30]);
    let own = open(&gguf, &dir.copy()).unwrap();
    assert!(own.is_complete());
    drop(own);
    faults::UNREADABLE.set((0..100).collect::<Vec<_>>().leak());
    let refused = open(&gguf, &dir.copy()).unwrap_err();
    assert!(
        refused.contains("the model's file") && refused.contains("cannot be read"),
        "{refused}"
    );
}

/// btrfs gives the room of a deleted file back with its next commit.
#[test]
fn room_that_is_not_back_yet_is_waited_for() {
    let dir = Scratch::new("unsettled");
    let gguf = write_model(&dir.0.join("model.gguf"), 22);
    let own = open(&gguf, &dir.copy()).unwrap();
    let (copier, said) =
        start(&own, experts(&gguf), Faults { unsettled: true, ..Faults::default() });
    finish(&copier);
    assert!(own.is_complete(), "{said:?}");
}
