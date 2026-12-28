//! The store against real files: restarts, the size limit, damage, sharing a
//! root between fingerprints, and the lock.

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use ares_state::ChainHash;

use crate::{
    Aligned, BLOCK, Begun, Config, Error, FileSystem, Fingerprint, Kind, PageStore, Part, Pending,
    has_no_cow, padded,
};

const PER_PAGE: u32 = 4;
/// Bytes of a test page and of its record on disk (a header block and the
/// page padded to a block).
const PAGE: usize = 1000;
const RECORD: u64 = (BLOCK + padded(PAGE)) as u64;

/// A fresh directory under the system temp dir, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ares-store-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fingerprint(name: &str) -> Fingerprint {
    Fingerprint::new(&[name.as_bytes(), b"q5_1 kv", &PER_PAGE.to_le_bytes()])
}

fn root_hash() -> ChainHash {
    ChainHash::root(b"model")
}

/// The contents of page `i` of the conversation `tokens`.
fn page_bytes(tokens: &[u64], i: usize) -> Vec<u8> {
    (0..PAGE).map(|b| (tokens[i * PER_PAGE as usize] as usize * 31 + i * 7 + b) as u8).collect()
}

fn put_page(store: &mut PageStore, hash: ChainHash, parent: ChainHash, depth: u32, bytes: &[u8]) {
    assert!(store.put(Kind::Page, hash, parent, depth, &[Part::whole(bytes)]).unwrap());
}

/// The place of a first page whose parts have the lengths `lens`, in a segment
/// made for it when none has room.
fn begin_page(store: &mut PageStore, hash: ChainHash, lens: &[u32]) -> Pending {
    loop {
        match store.begin(Kind::Page, hash, root_hash(), 1, lens).unwrap() {
            Begun::Record(pending) => return pending,
            Begun::Segment(new) => store.add_segment(new.make().unwrap()),
            Begun::Stored => panic!("the page is stored"),
        }
    }
}

/// Stores every full page of `tokens`, a checkpoint on every second page, and
/// returns the page hashes.
fn put_conversation(store: &mut PageStore, tokens: &[u64]) -> Vec<ChainHash> {
    let mut hash = root_hash();
    let mut hashes = Vec::new();
    let per_page = std::hint::black_box(PER_PAGE as usize);
    for (i, page_tokens) in tokens.chunks_exact(per_page).enumerate() {
        let parent = hash;
        hash = hash.extend(page_tokens);
        put_page(store, hash, parent, i as u32 + 1, &page_bytes(tokens, i));
        if i % 2 == 1 {
            // Two parts, as a model on two devices has them.
            let (a, b) = (vec![i as u8; 300], vec![!(i as u8); 70]);
            let parts = [Part { buf: &a, len: 300, tag: 7 }, Part { buf: &b, len: 70, tag: 9 }];
            assert!(store.put(Kind::State, hash, parent, i as u32 + 1, &parts).unwrap());
        }
        hashes.push(hash);
    }
    hashes
}

fn segments(dir: &Path, extension: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == extension))
        .collect();
    files.sort();
    files
}

#[test]
fn the_pages_under_a_parent_are_its_next_pages_and_its_tails_across_a_restart() {
    let dir = TempDir::new("children");
    let tokens: Vec<u64> = (200..216).collect();
    let fp = fingerprint("a");
    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    let hashes = put_conversation(&mut store, &tokens);
    // Two tails under the second page: a partly used page is stored under the
    // hash of its tokens, one deeper than the page it goes on from.
    let tails = [hashes[1].extend(&[7, 8]), hashes[1].extend(&[7, 9, 10])];
    for tail in tails {
        put_page(&mut store, tail, hashes[1], 3, &[1; 10]);
    }
    let children = |store: &PageStore, parent: ChainHash| {
        let mut children: Vec<ChainHash> = store.children(parent).collect();
        children.sort_by_key(|hash| hash.to_bytes());
        children
    };
    let mut under = vec![hashes[2], tails[0], tails[1]];
    under.sort_by_key(|hash| hash.to_bytes());
    assert_eq!(children(&store, hashes[1]), under);
    assert_eq!(children(&store, root_hash()), [hashes[0]]);
    assert_eq!(children(&store, hashes[3]), []);
    store.forget(Kind::Page, tails[0]);
    under.retain(|hash| *hash != tails[0]);
    assert_eq!(children(&store, hashes[1]), under);
    store.flush().sync().unwrap();
    drop(store);

    // A restart finds them again from the records' headers (the forgotten
    // tail's bytes are still on the drive: forgetting is the index's).
    let store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    let mut again = vec![hashes[2], tails[0], tails[1]];
    again.sort_by_key(|hash| hash.to_bytes());
    assert_eq!(children(&store, hashes[1]), again);
}

#[test]
fn records_survive_a_restart_and_are_found_by_walking_the_prompt() {
    let dir = TempDir::new("restart");
    let tokens: Vec<u64> = (100..122).collect();
    let fp = fingerprint("a");

    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    assert!(store.is_empty());
    let hashes = put_conversation(&mut store, &tokens);
    assert_eq!(hashes.len(), 5, "22 tokens are 5 full pages of 4");
    assert_eq!((store.len(), store.states()), (5, 2));
    // Storing a record again writes nothing.
    let before = store.bytes();
    assert!(!store.put(Kind::Page, hashes[0], root_hash(), 1, &[Part::whole(&[1, 2, 3])]).unwrap());
    assert!(!store.put(Kind::State, hashes[1], hashes[0], 2, &[Part::whole(&[1])]).unwrap());
    assert_eq!(store.bytes(), before);
    store.flush().sync().unwrap();
    drop(store);

    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    assert_eq!((store.len(), store.states()), (5, 2));
    assert_eq!(store.bytes(), before);
    assert_eq!(store.lookup(root_hash(), &tokens, PER_PAGE), hashes);

    let mut out = Vec::new();
    for (i, hash) in hashes.iter().enumerate() {
        assert_eq!(store.read(Kind::Page, *hash, &mut out).unwrap(), Some(vec![0]));
        assert_eq!(out, [page_bytes(&tokens, i)]);
        let stored = store.stat(Kind::Page, *hash).unwrap();
        assert_eq!(stored.parent, if i == 0 { root_hash() } else { hashes[i - 1] });
        assert_eq!(stored.depth, i as u32 + 1);
        if i % 2 == 1 {
            assert_eq!(store.read(Kind::State, *hash, &mut out).unwrap(), Some(vec![7, 9]));
            assert_eq!(out, [vec![i as u8; 300], vec![!(i as u8); 70]]);
            assert_eq!(store.stat(Kind::State, *hash).unwrap().parts, [(300, 7), (70, 9)]);
        } else {
            assert!(!store.contains(Kind::State, *hash));
            assert_eq!(store.read(Kind::State, *hash, &mut out).unwrap(), None);
        }
    }

    // A prompt that shares the first 9 tokens resumes after 2 pages, and a
    // different context finds nothing.
    let mut other = tokens[..9].to_vec();
    other.extend([7; 12]);
    assert_eq!(store.lookup(root_hash(), &other, PER_PAGE), hashes[..2]);
    assert!(store.lookup(ChainHash::root(b"other model"), &tokens, PER_PAGE).is_empty());
    assert_eq!(store.read(Kind::Page, root_hash().extend(&[9; 4]), &mut out).unwrap(), None);
}

#[test]
fn parts_are_read_into_aligned_buffers_outside_of_the_store() {
    let dir = TempDir::new("aligned");
    let mut store = PageStore::open(&dir.0, fingerprint("a"), Config::default()).unwrap();
    let hash = root_hash().extend(&[1; 4]);
    let mut source = Aligned::new(3 * BLOCK);
    for (i, byte) in source.iter_mut().enumerate() {
        *byte = (i * 13) as u8;
    }
    let len = 2 * BLOCK + 77;
    let mut pending = begin_page(&mut store, hash, &[len as u32, 5]);
    // Nothing is known before the record is written and committed.
    assert!(store.locate(Kind::Page, hash).is_none());
    let small = [1u8, 2, 3, 4, 5];
    pending
        .write(&[Part { buf: &source, len, tag: 3 }, Part { buf: &small, len: 5, tag: 4 }])
        .unwrap();
    assert!(store.commit(pending).is_some());
    assert_eq!(store.bytes(), (BLOCK + 3 * BLOCK + BLOCK) as u64);

    let located = store.locate(Kind::Page, hash).unwrap();
    assert_eq!(located.parts(), [(len as u32, 3), (5, 4)]);
    let reader = std::thread::spawn(move || {
        let (mut a, mut b) = (Aligned::new(3 * BLOCK), vec![0u8; 5]);
        located.read_part(0, &mut a).unwrap();
        located.read_part(1, &mut b).unwrap();
        assert!(located.verify(&[&a[..len], &b]));
        assert!(!located.verify(&[&a[..len - 1], &b]));
        (a, b)
    });
    let (a, b) = reader.join().unwrap();
    assert_eq!(a[..len], source[..len]);
    assert_eq!(b, small);

    // A record that was begun and not written is not there after a restart,
    // and the next record takes its place.
    let lost = root_hash().extend(&[2; 4]);
    let pending = begin_page(&mut store, lost, &[100]);
    assert!(store.commit(pending).is_none(), "nothing was written");
    put_page(&mut store, root_hash().extend(&[3; 4]), root_hash(), 1, &[9; 100]);
    drop(store);
    let store = PageStore::open(&dir.0, fingerprint("a"), Config::default()).unwrap();
    assert_eq!(store.len(), 2);
    assert!(!store.contains(Kind::Page, lost));
}

#[test]
fn memory_the_kernel_cannot_pin_goes_through_the_transit_buffer_with_direct_io() {
    use crate::transit_probe::{REFUSE, USED};
    use std::os::unix::fs::OpenOptionsExt;

    let dir = TempDir::new("transit");
    let probe = dir.0.join("probe");
    let direct = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .custom_flags(libc::O_DIRECT)
        .open(&probe)
        .is_ok();
    if !direct {
        eprintln!("SKIP: the temp dir's filesystem has no direct I/O");
        return;
    }
    let mut store = PageStore::open(&dir.0, fingerprint("t"), Config::default()).unwrap();
    let hash = root_hash().extend(&[1; 4]);
    // Longer than the transit buffer, so it goes in pieces.
    let mut source = Aligned::new(5 * BLOCK);
    for (i, byte) in source.iter_mut().enumerate() {
        *byte = (i * 7 + i / BLOCK) as u8;
    }
    let len = 4 * BLOCK + 123;
    let small = [1u8, 2, 3];

    // As Vulkan's page-locked memory on amdgpu: every direct I/O on the
    // caller's buffer fails with EFAULT.
    REFUSE.set(true);
    USED.set(0);
    let mut pending = begin_page(&mut store, hash, &[len as u32, 3]);
    pending
        .write(&[Part { buf: &source, len, tag: 1 }, Part { buf: &small, len: 3, tag: 2 }])
        .unwrap();
    assert!(store.commit(pending).is_some());
    // The aligned part and the header block; the small part is not aligned
    // and goes through the page cache as before.
    assert_eq!(USED.get(), 2);

    let located = store.locate(Kind::Page, hash).unwrap();
    let mut a = Aligned::new(5 * BLOCK);
    located.read_part(0, &mut a).unwrap();
    assert_eq!(USED.get(), 3);
    let mut b = [0u8; 3];
    located.read_part(1, &mut b).unwrap();
    assert!(located.verify(&[&a[..len], &b]));
    assert_eq!(a[..len], source[..len]);

    // Without the refusal the same record reads straight into the buffer.
    REFUSE.set(false);
    let mut direct_read = Aligned::new(5 * BLOCK);
    located.read_part(0, &mut direct_read).unwrap();
    assert_eq!(USED.get(), 3);
    assert_eq!(direct_read[..len], source[..len]);
    drop(store);
    let mut store = PageStore::open(&dir.0, fingerprint("t"), Config::default()).unwrap();
    assert!(store.locate(Kind::Page, hash).is_some(), "the header written in transit");
}

#[test]
fn the_least_recently_used_segments_go_when_the_limit_is_reached() {
    let dir = TempDir::new("limit");
    // Three records per segment, room for four segments.
    let config = Config { max_bytes: 12 * RECORD, segment_bytes: 3 * RECORD };
    let mut store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
    let hash = |i: u32| root_hash().extend(&[u64::from(i); 4]);
    let page = vec![0xabu8; PAGE];
    for i in 0..9 {
        put_page(&mut store, hash(i), root_hash(), 1, &page);
    }
    assert_eq!(store.len(), 9);

    // Page 0 is used again, which makes the second segment the oldest.
    let mut out = Vec::new();
    assert!(store.read(Kind::Page, hash(0), &mut out).unwrap().is_some());
    for i in 9..15 {
        put_page(&mut store, hash(i), root_hash(), 1, &page);
    }
    assert!(store.bytes() <= config.max_bytes);
    assert!(store.contains(Kind::Page, hash(0)), "the segment that was read stays");
    assert!(!store.contains(Kind::Page, hash(3)), "the segment not used the longest went");
    assert!(store.contains(Kind::Page, hash(14)));
    assert_eq!(store.len(), 12);
    assert_eq!(store.evicted_segments(), 1);
    assert_eq!(segments(&dir.0.join(fingerprint("a").hex()), "pages").len(), 4);

    // A drive that is full gets room whatever the limit says.
    assert_eq!(store.make_room(1), 3 * RECORD);
    store.chores().run();
    assert_eq!(store.len(), 9);

    // The limit also holds after a restart with a smaller budget.
    drop(store);
    let small = Config { max_bytes: 6 * RECORD, segment_bytes: 3 * RECORD };
    let store = PageStore::open(&dir.0, fingerprint("a"), small).unwrap();
    assert!(store.bytes() <= small.max_bytes);
    assert_eq!(store.len(), 6);

    // A record that cannot fit in a segment is refused.
    drop(store);
    let mut store = PageStore::open(&dir.0, fingerprint("a"), small).unwrap();
    let huge = vec![0u8; 8 * BLOCK];
    assert!(matches!(
        store.put(Kind::Page, hash(99), root_hash(), 1, &[Part::whole(&huge)]),
        Err(Error::TooLarge { .. })
    ));
}

#[test]
fn what_nothing_can_reach_goes_before_what_was_used_least_recently() {
    let dir = TempDir::new("unreachable");
    // Two records per segment.
    let config = Config { max_bytes: 9 * RECORD, segment_bytes: 2 * RECORD };
    let mut store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
    let page = vec![1u8; PAGE];
    // Conversation A: pages 1 and 2 in the first segment, 3 and 4 in the
    // second; conversation B: two pages in the third segment.
    let a: Vec<ChainHash> = (1..=4u64).map(|i| root_hash().extend(&[i; 8])).collect();
    let b: Vec<ChainHash> = (1..=2u64).map(|i| root_hash().extend(&[50 + i; 8])).collect();
    for (i, hash) in a.iter().enumerate() {
        let parent = if i == 0 { root_hash() } else { a[i - 1] };
        put_page(&mut store, *hash, parent, i as u32 + 1, &page);
    }
    put_page(&mut store, b[0], root_hash(), 1, &page);
    put_page(&mut store, b[1], b[0], 2, &page);
    // The checkpoint at the end of A's third page, in a segment of states.
    assert!(store.put(Kind::State, a[2], a[1], 3, &[Part::whole(&[5; 100])]).unwrap());
    // Everything of A is used after B.
    assert_eq!(store.lookup(root_hash(), &[], PER_PAGE), []);
    for hash in &a {
        assert!(store.locate(Kind::Page, *hash).is_some());
    }
    assert!(store.locate(Kind::State, a[2]).is_some());
    // A's first segment is lost (as when the limit took it earlier): its later
    // pages and its checkpoint cannot be reached by any prompt.
    let first = segments(&dir.0.join(fingerprint("a").hex()), "pages").remove(0);
    drop(store);
    std::fs::remove_file(first).unwrap();
    let mut store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
    assert_eq!((store.len(), store.states()), (4, 1));

    // New pages pass the limit: A's unreachable segment goes although B's was
    // used longer ago.
    let c: Vec<ChainHash> = (1..=5u64).map(|i| root_hash().extend(&[90 + i; 8])).collect();
    for (i, hash) in c.iter().enumerate() {
        let parent = if i == 0 { root_hash() } else { c[i - 1] };
        put_page(&mut store, *hash, parent, i as u32 + 1, &page);
    }
    assert!(store.bytes() <= config.max_bytes);
    assert!(!store.contains(Kind::Page, a[2]) && !store.contains(Kind::Page, a[3]));
    assert!(store.contains(Kind::Page, b[0]) && store.contains(Kind::Page, b[1]));
    assert!(c.iter().all(|hash| store.contains(Kind::Page, *hash)));
}

#[test]
fn a_state_written_alone_counts_as_reached_until_the_store_is_opened_again() {
    let dir = TempDir::new("alone");
    // Two records per segment.
    let config = Config { max_bytes: 8 * RECORD, segment_bytes: 2 * RECORD };
    let mut store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
    let page = vec![1u8; PAGE];
    let pages = |base: u64| -> Vec<ChainHash> {
        (1..=4u64).map(|i| root_hash().extend(&[base + i; 8])).collect()
    };
    let chain = |store: &mut PageStore, hashes: &[ChainHash]| {
        for (i, hash) in hashes.iter().enumerate() {
            let parent = if i == 0 { root_hash() } else { hashes[i - 1] };
            put_page(store, *hash, parent, i as u32 + 1, &page);
        }
    };
    let b = pages(10);
    chain(&mut store, &b[..2]);
    // Checkpoints whose pages the devices kept: the store has none of their
    // pages (#90). The first two fill a segment of states.
    let alone = pages(20);
    for hash in &alone[..3] {
        assert!(store.put(Kind::State, *hash, root_hash(), 1, &[Part::whole(&[5; 100])]).unwrap());
    }
    // New pages pass the limit: the pages used least recently go, not the
    // checkpoints this process wrote after them.
    let c = pages(30);
    chain(&mut store, &c);
    assert!(store.bytes() <= config.max_bytes);
    assert!(!store.contains(Kind::Page, b[0]), "the segment used least recently went");
    assert!(alone[..3].iter().all(|hash| store.contains(Kind::State, *hash)));

    // Another process holds none of their pages: nothing reaches them, and
    // they go first.
    drop(store);
    let mut store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
    let d = pages(40);
    chain(&mut store, &d[..2]);
    assert!(store.bytes() <= config.max_bytes);
    assert!(store.states() < 3, "a segment of checkpoints went first");
    assert!(c.iter().chain(&d[..2]).all(|hash| store.contains(Kind::Page, *hash)));
}

#[test]
fn the_order_of_use_carries_over_a_restart() {
    let dir = TempDir::new("order");
    let config = Config { max_bytes: 6 * RECORD, segment_bytes: 2 * RECORD };
    // A clock the test moves.
    let seconds = Arc::new(AtomicU64::new(1_000_000));
    let clock = {
        let seconds = seconds.clone();
        Arc::new(move || {
            SystemTime::UNIX_EPOCH + Duration::from_secs(seconds.load(Ordering::SeqCst))
        })
    };
    let hash = |i: u32| root_hash().extend(&[u64::from(i); 4]);
    let page = vec![3u8; PAGE];
    let mut store = PageStore::open_with(&dir.0, fingerprint("a"), config, clock.clone()).unwrap();
    for i in 0..6 {
        seconds.fetch_add(1000, Ordering::SeqCst);
        put_page(&mut store, hash(i), root_hash(), 1, &page);
    }
    // The first segment is used an hour later than the others.
    seconds.fetch_add(3600, Ordering::SeqCst);
    assert!(store.locate(Kind::Page, hash(0)).is_some());
    drop(store);

    let mut store = PageStore::open_with(&dir.0, fingerprint("a"), config, clock).unwrap();
    assert_eq!(store.len(), 6);
    seconds.fetch_add(10, Ordering::SeqCst);
    put_page(&mut store, hash(6), root_hash(), 1, &page);
    assert!(store.contains(Kind::Page, hash(0)), "used last before the restart");
    assert!(!store.contains(Kind::Page, hash(2)), "the second segment was the oldest");
    assert!(store.contains(Kind::Page, hash(4)));
}

#[test]
fn what_matters_most_can_be_written_first_and_still_goes_last() {
    let dir = TempDir::new("matters");
    let config = Config { max_bytes: 6 * RECORD, segment_bytes: 2 * RECORD };
    let hash = |i: u32| root_hash().extend(&[u64::from(i); 4]);
    let page = vec![3u8; PAGE];
    for restart in [false, true] {
        let mut store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
        // Three segments. What was written first matters most, then the last.
        for i in 0..6 {
            put_page(&mut store, hash(i), root_hash(), 1, &page);
        }
        let first = store.segment_of(Kind::Page, hash(0)).unwrap();
        assert_eq!(first, (store.segment_of(Kind::Page, hash(1)).unwrap().0, 2 * RECORD));
        store.used_in_order([0, 1, 5, 9].map(|i| (Kind::Page, hash(i))));
        if restart {
            drop(store);
            store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
        }
        put_page(&mut store, hash(6), root_hash(), 1, &page);
        let has = |i: u32| store.contains(Kind::Page, hash(i));
        assert_eq!([0, 1, 2, 3, 4, 5].map(has), [true, true, false, false, true, true]);
        drop(store);
        std::fs::remove_dir_all(&dir.0).unwrap();
        std::fs::create_dir_all(&dir.0).unwrap();
    }
}

#[test]
fn damage_costs_only_the_damaged_records() {
    let dir = TempDir::new("damage");
    let fp = fingerprint("a");
    let tokens: Vec<u64> = (0..12).collect();
    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    let hashes = put_conversation(&mut store, &tokens);
    drop(store);
    let segment = segments(&dir.0.join(fp.hex()), "pages").remove(0);
    let file = std::fs::OpenOptions::new().read(true).write(true).open(&segment).unwrap();
    let full = file.metadata().unwrap().len();

    // A crash while the last record was written: the file ends early.
    file.set_len(full - 10).unwrap();
    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    assert_eq!(store.len(), 2, "the torn record is gone, the two before it are kept");
    assert_eq!(store.states(), 1, "the checkpoints are in a segment of their own");
    assert_eq!(store.lookup(root_hash(), &tokens, PER_PAGE), hashes[..2]);
    let good_len = std::fs::metadata(&segment).unwrap().len();
    assert_eq!(good_len, 2 * RECORD);
    drop(store);

    // Garbage after the last record is cut off the same way.
    file.write_all_at(&[0x5a; 5000], good_len).unwrap();
    let store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    assert_eq!(store.len(), 2);
    assert_eq!(std::fs::metadata(&segment).unwrap().len(), good_len);
    drop(store);

    // A flipped bit inside a page: reading it reports the page as absent and
    // forgets it; the other page is unaffected.
    let at = BLOCK as u64 + 17;
    let mut byte = [0u8; 1];
    file.read_exact_at(&mut byte, at).unwrap();
    file.write_all_at(&[byte[0] ^ 0x04], at).unwrap();
    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    let mut out = Vec::new();
    assert_eq!(store.read(Kind::Page, hashes[0], &mut out).unwrap(), None);
    assert!(!store.contains(Kind::Page, hashes[0]));
    assert!(store.read(Kind::Page, hashes[1], &mut out).unwrap().is_some());
    assert_eq!(out, [page_bytes(&tokens, 1)]);
    // The page can be stored again.
    put_page(&mut store, hashes[0], root_hash(), 1, &page_bytes(&tokens, 0));
    assert!(store.read(Kind::Page, hashes[0], &mut out).unwrap().is_some());
    assert_eq!(out, [page_bytes(&tokens, 0)]);

    // A directory that vanishes: what is open can still be read, a new segment
    // cannot be made, and the caller is told.
    std::fs::remove_dir_all(dir.0.join(fp.hex())).unwrap();
    assert!(store.read(Kind::Page, hashes[1], &mut out).unwrap().is_some());
    let small = Config { max_bytes: 1 << 30, segment_bytes: RECORD };
    drop(store);
    let mut store = PageStore::open(&dir.0, fp, small).unwrap();
    put_page(&mut store, hashes[0], root_hash(), 1, &page_bytes(&tokens, 0));
    std::fs::remove_dir_all(dir.0.join(fp.hex())).unwrap();
    let next = store.put(Kind::Page, hashes[1], hashes[0], 2, &[Part::whole(&[1; 10])]);
    assert!(matches!(next, Err(Error::Io { .. })), "{next:?}");
}

#[test]
fn fingerprints_do_not_see_each_other_and_old_ones_make_room_first() {
    let dir = TempDir::new("fingerprints");
    let config = Config { max_bytes: 12 * RECORD, segment_bytes: 3 * RECORD };
    let tokens: Vec<u64> = (0..24).collect();

    let mut old = PageStore::open(&dir.0, fingerprint("old quantization"), config).unwrap();
    let hashes = put_conversation(&mut old, &tokens);
    assert_eq!(old.len(), 6);
    let old_dir = dir.0.join(fingerprint("old quantization").hex());

    // While the old store is open elsewhere it is not touched, even when the
    // new one cannot stay within the limit because of it.
    let mut new = PageStore::open(&dir.0, fingerprint("new quantization"), config).unwrap();
    assert!(new.is_empty(), "pages of another fingerprint are never offered");
    assert!(new.lookup(root_hash(), &tokens, PER_PAGE).is_empty());
    put_conversation(&mut new, &tokens);
    assert!(old_dir.exists());
    assert!(old.contains(Kind::Page, hashes[0]));
    drop(new);
    drop(old);

    // With the old store closed, opening the new one removes it to get
    // within the limit, and keeps its own pages.
    let new = PageStore::open(&dir.0, fingerprint("new quantization"), config).unwrap();
    assert!(!old_dir.exists());
    assert_eq!(new.len(), 6);
    assert_ne!(fingerprint("a").hex(), fingerprint("b").hex());
    assert_eq!(fingerprint("a").hex().len(), 32);
}

#[test]
fn one_process_uses_a_store_at_a_time() {
    let dir = TempDir::new("lock");
    let first = PageStore::open(&dir.0, fingerprint("a"), Config::default()).unwrap();
    match PageStore::open(&dir.0, fingerprint("a"), Config::default()) {
        Err(Error::Locked { .. }) => {}
        other => panic!("expected the store to be locked, got {other:?}"),
    }
    drop(first);
    PageStore::open(&dir.0, fingerprint("a"), Config::default()).unwrap();
}

/// A child has every open file until its exec, as a copy of the handle does: the store is free
/// all the same once it is closed.
#[test]
fn a_closed_store_is_free_while_a_copy_of_its_lock_is_open() {
    let dir = TempDir::new("lock-copy");
    let first = PageStore::open(&dir.0, fingerprint("a"), Config::default()).unwrap();
    let copy = first.lock.try_clone().unwrap();
    drop(first);
    PageStore::open(&dir.0, fingerprint("a"), Config::default()).unwrap();
    drop(copy);
}

#[test]
fn a_segment_takes_its_size_at_once_and_is_cut_to_its_records() {
    let dir = TempDir::new("preallocate");
    let fp = fingerprint("a");
    // Three records and a half fit in a segment.
    let config = Config { max_bytes: 64 * RECORD, segment_bytes: 3 * RECORD + RECORD / 2 };
    let mut store = PageStore::open(&dir.0, fp, config).unwrap();
    // A file system in memory gets nothing preallocated, and the test's directory may be one.
    store.preallocate = true;
    let hash = |i: u32| root_hash().extend(&[u64::from(i); 4]);
    let page = vec![0xabu8; PAGE];
    let len = |path: &Path| std::fs::metadata(path).unwrap().len();
    let files = || segments(&dir.0.join(fp.hex()), "pages");

    put_page(&mut store, hash(0), root_hash(), 1, &page);
    assert_eq!(len(&files()[0]), config.segment_bytes, "the whole segment at once");
    for i in 1..4 {
        put_page(&mut store, hash(i), root_hash(), 1, &page);
    }
    // The fourth record did not fit: the first segment is cut to its three as the second
    // begins.
    assert_eq!(files().len(), 2);
    assert_eq!(len(&files()[0]), 3 * RECORD);
    assert_eq!(len(&files()[1]), config.segment_bytes);
    drop(store);
    assert_eq!(len(&files()[1]), RECORD, "closed, the segment being written is cut too");

    // A crash leaves the segment being written at its whole size, zeros after its records:
    // they end it, as a torn record does.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&files()[1])
        .unwrap()
        .set_len(config.segment_bytes)
        .unwrap();
    let mut store = PageStore::open(&dir.0, fp, config).unwrap();
    assert_eq!(store.len(), 4);
    assert_eq!(len(&files()[1]), RECORD);
    let mut out = Vec::new();
    assert!(store.read(Kind::Page, hash(3), &mut out).unwrap().is_some());
    assert_eq!(out, [page]);
}

#[test]
fn the_index_decides_about_files_and_leaves_the_work_to_whoever_runs_its_chores() {
    let dir = TempDir::new("chores");
    let fp = fingerprint("a");
    // Two records a segment, two segments.
    let config = Config { max_bytes: 4 * RECORD, segment_bytes: 2 * RECORD };
    let mut store = PageStore::open(&dir.0, fp, config).unwrap();
    let hash = |i: u32| root_hash().extend(&[u64::from(i); 4]);
    let page = vec![0xabu8; PAGE];
    let files = || segments(&dir.0.join(fp.hex()), "pages");
    let write = |store: &mut PageStore, i: u32| {
        let mut pending = begin_page(store, hash(i), &[PAGE as u32]);
        pending.write(&[Part::whole(&page)]).unwrap();
        assert!(store.commit(pending).is_some());
    };
    // Whoever begins a record that needs a segment is told so, and nothing is made yet: a
    // store behind a lock makes nobody wait for a file (#482).
    let begun = store.begin(Kind::Page, hash(0), root_hash(), 1, &[PAGE as u32]).unwrap();
    assert!(matches!(begun, Begun::Segment(_)));
    assert_eq!(files().len(), 0);
    for i in 0..5 {
        write(&mut store, i);
    }
    // The fifth record is beyond the limit: the first segment's records are not known any
    // more, and its file goes with the chores.
    assert_eq!((store.contains(Kind::Page, hash(0)), store.len()), (false, 3));
    assert_eq!(store.bytes(), 3 * RECORD);
    assert_eq!(files().len(), 3);
    store.chores().run();
    assert_eq!(files().len(), 2);
    // Nobody runs the last ones: the drop does.
    for i in 5..7 {
        write(&mut store, i);
    }
    assert_eq!(files().len(), 3);
    drop(store);
    assert_eq!(files().len(), 2);
}

#[test]
fn segments_on_btrfs_are_made_without_copy_on_write() {
    // The temp directory (`TMPDIR`) has to be on btrfs for this test to see anything.
    let dir = TempDir::new("no-cow");
    if FileSystem::of(&dir.0) != FileSystem::Btrfs {
        eprintln!("skipped: {} is not on btrfs", dir.0.display());
        return;
    }
    let fp = fingerprint("a");
    let mut store = PageStore::open(&dir.0, fp, Config::default()).unwrap();
    put_page(&mut store, root_hash().extend(&[1; 4]), root_hash(), 1, &[3; PAGE]);
    let open = |path: &Path| std::fs::File::open(path).unwrap();
    assert!(has_no_cow(&open(&dir.0.join(fp.hex()))), "the store's directory");
    assert!(has_no_cow(&open(&segments(&dir.0.join(fp.hex()), "pages")[0])), "its segment");
}

/// The user's own folders beside the store are not the store's to delete.
#[test]
fn a_folder_that_is_no_store_is_left_alone() {
    let dir = TempDir::new("not-a-store");
    let models = dir.0.join("my-models");
    std::fs::create_dir_all(models.join("nested")).unwrap();
    std::fs::write(models.join("model.gguf"), vec![7u8; 64 << 10]).unwrap();
    std::fs::write(models.join("nested").join("notes.txt"), b"mine").unwrap();
    // A name like a fingerprint's alone does not make a store either.
    let hex = dir.0.join(fingerprint("b").hex());
    std::fs::create_dir(&hex).unwrap();
    std::fs::write(hex.join("photo.raw"), vec![7u8; 64 << 10]).unwrap();
    // Nor does a lock file alone.
    std::fs::write(models.join("LOCK"), b"").unwrap();
    let config = Config { max_bytes: 32 << 10, segment_bytes: 16 << 10 };
    let _store = PageStore::open(&dir.0, fingerprint("a"), config).unwrap();
    assert!(
        models.join("nested").join("notes.txt").exists(),
        "opening the store deleted {models:?}"
    );
    assert!(hex.join("photo.raw").exists(), "opening the store deleted {hex:?}");
}

/// A store whose removal stops half way stays a store, so that the next open counts what is
/// left and removes it. A file system lists the newest file first, or last: what cannot be
/// removed is made before the lock file and after it.
#[test]
fn a_store_that_was_removed_in_part_goes_at_the_next_open() {
    use std::os::unix::fs::PermissionsExt;
    let allow = |path: &Path, mode| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let config = Config { max_bytes: 3 * RECORD, segment_bytes: 3 * RECORD };
    let tokens: Vec<u64> = (0..24).collect();
    for before in [true, false] {
        let dir = TempDir::new("removed-in-part");
        let old_dir = dir.0.join(fingerprint("old").hex());
        let stuck = old_dir.join("stuck");
        let make_stuck = || {
            std::fs::create_dir_all(&stuck).unwrap();
            std::fs::write(stuck.join("file"), b"stays").unwrap();
            allow(&stuck, 0o555);
        };
        if before {
            make_stuck();
        }
        let large = Config { max_bytes: 12 * RECORD, ..config };
        let mut old = PageStore::open(&dir.0, fingerprint("old"), large).unwrap();
        put_conversation(&mut old, &tokens);
        drop(old);
        if !before {
            make_stuck();
        }

        drop(PageStore::open(&dir.0, fingerprint("new"), config).unwrap());
        if !stuck.exists() {
            // Root may remove everything, so nothing stopped half way.
            continue;
        }
        let locked = old_dir.join("LOCK").exists();
        allow(&stuck, 0o755);
        assert!(locked, "the rest of the store is not known as one (stuck first: {before})");
        assert!(segments(&old_dir, "pages").is_empty(), "what can go has gone");

        let nothing = Config { max_bytes: 0, ..config };
        drop(PageStore::open(&dir.0, fingerprint("new"), nothing).unwrap());
        assert!(!old_dir.exists(), "the next open removes the rest (stuck first: {before})");
    }
}
