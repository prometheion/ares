//! The cache's own tests: places, checkpoints, the levels and the allowance.

use std::sync::Arc;

use ares_state::Priority;

use super::anchors::Newcomer;
use super::*;

impl Cache {
    /// [`Cache::save_as`] of a root or of a reply's checkpoint.
    fn save(&mut self, slot: u32, hash: ChainHash, owner: Owner, root: bool) -> Saved {
        let incoming = if root { Incoming::Root } else { Incoming::Reply };
        self.save_as(slot, hash, owner, root, incoming)
    }

    /// The checkpoint that goes first goes, as for memory that is taken from the cache.
    fn give_up_checkpoint(&mut self) -> bool {
        self.give_up_first(For::Floor)
    }
}

const PER_PAGE: u32 = 4;

/// A cache for a model whose checkpoints take 100 bytes, with room for
/// `places` of them.
fn cache(places: u64) -> Cache {
    let config = RuntimeConfig {
        cells_per_page: PER_PAGE,
        cache_ram: places * 100,
        ..RuntimeConfig::default()
    };
    Cache::new(
        "m",
        &PrefixCache { checkpoint_bytes: vec![100], tails_per_slot: None, chunk_bytes: 0 },
        None,
        &config,
    )
}

/// Three pages of one sequence in the index, which has let go of them.
fn three_pages(cache: &mut Cache, pool: &mut PagePool) -> Vec<ChainHash> {
    pages(cache, pool, 3)
}

fn pages(cache: &mut Cache, pool: &mut PagePool, pages: u32) -> Vec<ChainHash> {
    let cells = u64::from(pages * PER_PAGE);
    let tokens: Vec<u64> = (0..cells).collect();
    let mut chain = cache.chain(&tokens);
    let mut seq = Sequence::new();
    seq.append(pool, cells).unwrap();
    cache.index.publish(pool, &mut seq, &mut chain, &tokens, cells, Priority::NORMAL);
    seq.release(pool);
    chain.hashes().to_vec()
}

/// Writes a record of a step with rows of every slot and returns its copies.
fn written(cache: &mut Cache) -> (Vec<StateCopy>, Vec<PageCopy>) {
    written_with(cache, Checks::Step(&|_| true))
}

fn written_with(cache: &mut Cache, checks: Checks<'_>) -> (Vec<StateCopy>, Vec<PageCopy>) {
    let mut buffer = vec![0u8; 1024];
    let mut writer = RecordWriter::new(&mut buffer, 1, 0, 0).unwrap();
    cache.write_copies(&mut writer, checks).unwrap();
    let used = writer.finish().unwrap();
    let record = crate::RecordView::new(&buffer[..used]).unwrap();
    (
        (0..record.state_copies()).map(|i| record.state_copy(i)).collect(),
        (0..record.page_copies()).map(|i| record.page_copy(i)).collect(),
    )
}

/// A fault of a sequence gives up the checkpoints of it that no check has passed (#291): the
/// one the record of a step that only drafted carried before the round that found it wrong,
/// and the one the first piece of a paused step checked, whose rest found it. Once a step
/// with rows of the slot has run without a fault, its checkpoints are sound.
#[test]
fn a_fault_gives_up_the_checkpoints_no_check_has_passed() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(4);
    let hashes = three_pages(&mut cache, &mut pool);
    let (round, drafts, beside) = (|_: u32| true, |_: u32| false, |slot: u32| slot == 1);
    // The drafts' step carries the copy, and the round after it finds the sequence wrong.
    assert!(cache.save(0, hashes[0], Owner(1), false).taken);
    written_with(&mut cache, Checks::Step(&drafts));
    written_with(&mut cache, Checks::Step(&round));
    cache.forget_slot(0, Owner(1));
    assert_eq!(cache.index.checkpoint(hashes[0]), None);
    // A round passed it: a fault in a later step leaves it.
    assert!(cache.save(0, hashes[1], Owner(1), false).taken);
    written_with(&mut cache, Checks::Step(&round));
    written_with(&mut cache, Checks::Step(&drafts));
    cache.forget_slot(0, Owner(1));
    assert!(cache.index.checkpoint(hashes[1]).is_some());
    // A round of other slots checks nothing of it, and the rest of a paused step belongs to
    // that step.
    assert!(cache.save(0, hashes[2], Owner(1), false).taken);
    written_with(&mut cache, Checks::Step(&beside));
    written_with(&mut cache, Checks::Step(&round));
    written_with(&mut cache, Checks::Resumed);
    cache.forget_slot(0, Owner(1));
    assert_eq!(cache.index.checkpoint(hashes[2]), None);
    assert!(cache.index.checkpoint(hashes[1]).is_some());
}

#[test]
fn a_root_keeps_its_place_while_the_other_checkpoints_take_turns() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(2);
    let hashes = three_pages(&mut cache, &mut pool);
    // The end of a system prompt, then two more checkpoints of the same
    // request: the budget holds two, and the plain one goes.
    assert!(cache.save(0, hashes[0], Owner(1), true).taken);
    assert!(cache.save(0, hashes[1], Owner(1), false).taken);
    let third = cache.save(0, hashes[2], Owner(1), false);
    assert_eq!((third.taken, third.dropped), (true, 1));
    assert!(cache.index.is_root(hashes[0]));
    assert_eq!(cache.index.checkpoint(hashes[1]), None);
    // A prompt that finds the root as another text's plain checkpoint
    // marks it.
    assert!(!cache.save(1, hashes[2], Owner(2), true).taken);
    assert!(cache.index.is_root(hashes[2]));
}

#[test]
fn with_one_place_an_end_state_does_not_push_out_its_own_anchor() {
    let mut pool = PagePool::new(16, PER_PAGE);
    let mut cache = cache(1);
    let hashes = pages(&mut cache, &mut pool, 5);
    cache.turn_starts(Owner(1), 16, &[]);
    assert!(cache.save_as(0, hashes[3], Owner(1), false, Incoming::Anchor).taken);
    cache.turn_ended(Owner(1), true);
    // It spares 4 rows, the anchor all 16.
    assert!(!cache.save_end(0, hashes[4], Owner(1)).taken);
    assert!(cache.index.checkpoint(hashes[3]).is_some());
    // The end state of the next request, which has no anchor, takes the place.
    let other = cache.save_end(1, hashes[4], Owner(2));
    assert_eq!((other.taken, other.dropped), (true, 1));
    // With room for two one before the anchor goes, and the anchor stays.
    let mut roomy = super::tests::cache(2);
    let hashes = pages(&mut roomy, &mut pool, 5);
    roomy.turn_starts(Owner(1), 16, &[]);
    assert!(roomy.save(0, hashes[1], Owner(1), false).taken);
    assert!(roomy.save_as(0, hashes[3], Owner(1), false, Incoming::Anchor).taken);
    roomy.turn_ended(Owner(1), true);
    let end = roomy.save_end(0, hashes[4], Owner(1));
    assert_eq!((end.taken, end.dropped), (true, 1));
    assert!(roomy.index.checkpoint(hashes[3]).is_some());
}

#[test]
fn with_one_place_and_a_drive_an_end_state_takes_the_place_from_an_anchor_written_ahead() {
    // An agent's next turn sends the reply back whole after a tool call, and
    // resumes at the end state; the anchor waits on the drive for a turn that
    // parts inside the reply (#90). It is written ahead while the reply is
    // computed: a chat's next question comes at once and must find it there
    // (review 1 of #90).
    let mut f = Following::with("end-anchor", true, STATE);
    let mut devices = Devices::default();
    let hashes = f.ended(0, 5);
    f.cache.turn_starts(Owner(1), 16, &[]);
    assert_eq!(f.cache.policy_now().capacity(), 1);
    assert!(f.cache.save_as(0, hashes[3], Owner(1), false, Incoming::Anchor).taken);
    let (copies, _) = written(&mut f.cache);
    assert_eq!(copies.len(), 1);
    // Copied: it goes to the drive ahead and stays in its place.
    let asked = f.pumped(&mut devices);
    assert_eq!(of(&asked, TransferKind::StateOut).len(), 1, "{asked:?}");
    assert_eq!(f.written().states_written, 1);
    assert!(f.cache.index.checkpoint(hashes[3]).is_some());
    // Then the end state takes the place, and nothing more is written.
    f.cache.turn_ended(Owner(1), true);
    let end = f.cache.save_end(0, hashes[4], Owner(1));
    assert_eq!((end.taken, end.dropped), (true, 1));
    assert_eq!(f.cache.index.checkpoint(hashes[3]), None);
    assert!(f.cache.states_out.is_empty());
}

#[test]
fn with_one_place_besides_the_roots_an_end_state_does_not_push_out_its_own_anchor() {
    // The agent suite: the roots of the system prompt keep their places,
    // and the one left over held the end state of a prompt instead of its
    // anchor, so the same prompt asked again replayed from the roots.
    let mut pool = PagePool::new(16, PER_PAGE);
    let mut cache = cache(2);
    let hashes = pages(&mut cache, &mut pool, 11);
    cache.turn_starts(Owner(1), 40, &[]);
    assert!(cache.save(0, hashes[4], Owner(1), true).taken);
    assert!(cache.save_as(0, hashes[9], Owner(1), false, Incoming::Anchor).taken);
    cache.turn_ended(Owner(1), true);
    assert!(!cache.save_end(0, hashes[10], Owner(1)).taken);
    assert!(cache.index.is_root(hashes[4]));
    assert!(cache.index.checkpoint(hashes[9]).is_some());
    // The end state of the next request takes the place; the root stays.
    cache.turn_starts(Owner(2), 44, &[]);
    let other = cache.save_end(1, hashes[10], Owner(2));
    assert_eq!((other.taken, other.dropped), (true, 1));
    assert!(cache.index.checkpoint(hashes[4]).is_some());
    assert_eq!(cache.index.checkpoint(hashes[9]), None);
}

#[test]
fn a_place_whose_checkpoint_is_dropped_waits_for_the_restore_that_reads_it() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(1);
    let hashes = three_pages(&mut cache, &mut pool);
    assert!(cache.save(0, hashes[0], Owner(1), false).taken);
    let (copies, _) = written(&mut cache);
    assert_eq!(copies, [StateCopy { kind: StateCopyKind::Save, slot: 0, place: 0 }]);

    // A start restores the place with the next record. Before that record
    // another checkpoint is taken: the budget holds one, so the first is
    // dropped from the index, and its place is not reused yet.
    cache.restore(3, CheckpointId(0), Owner(1));
    let second = cache.save_as(1, hashes[1], Owner(2), false, Incoming::Anchor);
    assert_eq!((second.taken, second.dropped), (false, 1), "the only place is still read");
    assert_eq!(cache.index.checkpoint(hashes[0]), None);
    let (copies, _) = written(&mut cache);
    assert_eq!(copies, [StateCopy { kind: StateCopyKind::Restore, slot: 3, place: 0 }]);

    // With the record written the place is free for the next checkpoint.
    assert!(cache.save_as(1, hashes[1], Owner(2), false, Incoming::Anchor).taken);
    let (copies, _) = written(&mut cache);
    assert_eq!(copies, [StateCopy { kind: StateCopyKind::Save, slot: 1, place: 0 }]);
}

#[test]
fn a_restore_that_is_cancelled_frees_the_place_that_waited_for_it() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(1);
    let hashes = three_pages(&mut cache, &mut pool);
    assert!(cache.save(0, hashes[0], Owner(1), false).taken);
    written(&mut cache);
    cache.restore(3, CheckpointId(0), Owner(1));
    assert!(!cache.save_as(1, hashes[1], Owner(2), false, Incoming::Anchor).taken);
    // The sequence that was to restore it ended before the record: the
    // restore is not carried out, and the place is free.
    assert!(cache.cancel_restore(3));
    assert!(!cache.cancel_restore(3));
    assert!(cache.save_as(1, hashes[1], Owner(2), false, Incoming::Anchor).taken);
    let (copies, _) = written(&mut cache);
    assert_eq!(copies, [StateCopy { kind: StateCopyKind::Save, slot: 1, place: 0 }]);
}

#[test]
fn a_checkpoint_dropped_before_its_save_ran_keeps_the_save_a_restore_of_its_record_reads() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(1);
    let hashes = three_pages(&mut cache, &mut pool);
    // A request's end state is saved with the next record, and the next turn restores it
    // in that record; a place for a save inside that turn's step then drops it. The save
    // stays, before the restore.
    assert!(cache.save(0, hashes[0], Owner(1), false).taken);
    cache.restore(0, CheckpointId(0), Owner(1));
    assert_eq!(
        cache.reserve(Incoming::Anchor, Owner(1), 0),
        (None, 1),
        "the only place is still read"
    );
    assert_eq!(cache.index.checkpoint(hashes[0]), None);
    let (copies, _) = written(&mut cache);
    assert_eq!(
        copies,
        [
            StateCopy { kind: StateCopyKind::Save, slot: 0, place: 0 },
            StateCopy { kind: StateCopyKind::Restore, slot: 0, place: 0 },
        ]
    );
    // When the restore is cancelled instead, its save has nothing to save.
    assert!(cache.save(1, hashes[1], Owner(2), false).taken);
    cache.restore(3, CheckpointId(0), Owner(1));
    assert_eq!(cache.reserve(Incoming::Anchor, Owner(1), 0), (None, 1));
    assert!(cache.cancel_restore(3));
    let (copies, _) = written(&mut cache);
    assert!(copies.is_empty(), "{copies:?}");
}

#[test]
fn with_a_drive_a_save_inside_a_step_takes_the_place_its_restore_reads() {
    // One place, and the next turn restores the request's end state from it in
    // the record of its first step; a place for the anchor inside that step's
    // rows is the restored one: the record's copies run before the step's rows,
    // so the save stays before the restore, and the save inside the rows writes
    // the place after both (#90). The end state's save had not run: it is not
    // written to the drive.
    let mut f = Following::with("inner-restored", true, STATE);
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[0], Owner(1), false).taken);
    let id = f.cache.index.checkpoint(hashes[0]).unwrap();
    let place = id.0 as u32;
    f.cache.restore(0, id, Owner(1));
    assert_eq!(
        f.cache.reserve(Incoming::Anchor, Owner(1), 0),
        (Some(place), 1),
        "the place the restore reads"
    );
    assert_eq!(f.cache.index.checkpoint(hashes[0]), None);
    assert!(f.cache.states_out.is_empty());
    let (copies, _) = written(&mut f.cache);
    assert_eq!(
        copies,
        [
            StateCopy { kind: StateCopyKind::Save, slot: 0, place },
            StateCopy { kind: StateCopyKind::Restore, slot: 0, place },
        ]
    );
    // The save inside names its page at the commit.
    assert!(f.cache.attach(place, hashes[1], Owner(1), false, Incoming::Plain).taken);
    assert_eq!(f.cache.index.checkpoint(hashes[1]), Some(id));
}

#[test]
fn a_model_that_keeps_state_per_tail_limits_the_tails_per_slot() {
    let config =
        RuntimeConfig { cells_per_page: PER_PAGE, max_slots: 2, ..RuntimeConfig::default() };
    let spec = PrefixCache { checkpoint_bytes: vec![100], tails_per_slot: Some(1), chunk_bytes: 0 };
    let mut cache = Cache::new("m", &spec, None, &config);
    let mut pool = PagePool::new(16, PER_PAGE);
    let root = ChainHash::root(b"m");
    let mut dropped = Vec::new();
    for i in 0..3u32 {
        let mut seq = Sequence::new();
        seq.append(&mut pool, 2).unwrap();
        let prior = root.extend(&[u64::from(i)]);
        dropped.push(cache.index.insert_tail(
            &mut pool,
            prior,
            &[7, 8],
            seq.pages()[0],
            Priority::NORMAL,
        ));
        seq.release(&mut pool);
    }
    assert_eq!(cache.index.tails(), 2, "one tail for each of the two slots");
    assert_eq!(dropped.iter().filter(|d| d.is_some()).count(), 1);

    // No limit without the model asking for one.
    let spec = PrefixCache { checkpoint_bytes: vec![100], tails_per_slot: None, chunk_bytes: 0 };
    let mut cache = Cache::new("m", &spec, None, &config);
    for i in 0..3u32 {
        let mut seq = Sequence::new();
        seq.append(&mut pool, 2).unwrap();
        cache.index.insert_tail(
            &mut pool,
            root.extend(&[u64::from(i)]),
            &[7, 8],
            seq.pages()[0],
            Priority::NORMAL,
        );
        seq.release(&mut pool);
    }
    assert_eq!(cache.index.tails(), 3);
}

/// The pages before a number that only the index holds are counted as they are listed: full pages,
/// not the partly used ones at which a turn ended.
#[test]
fn only_full_pages_that_nobody_reads_are_idle() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(1);
    let mut seq = Sequence::new();
    seq.append(&mut pool, 2).unwrap();
    let root = cache.chain(&[]).before(0);
    cache.index.insert_tail(&mut pool, root, &[1, 2], seq.pages()[0], Priority::NORMAL);
    seq.release(&mut pool);
    assert_eq!(cache.index.tails(), 1);
    assert!(!cache.has_idle_before(&pool, 8) && cache.idle_before(&pool, 8, 8).is_empty());
    let hashes = three_pages(&mut cache, &mut pool);
    let first = cache.index.page(hashes[0]).unwrap().0;
    assert!(cache.has_idle_before(&pool, first.0 + 1));
    assert_eq!(cache.idle_before(&pool, first.0 + 1, 8), [first]);
    assert!(!cache.has_idle_before(&pool, first.0));
    let reader = Sequence::from_shared(&mut pool, &[first], u64::from(PER_PAGE));
    assert!(!cache.has_idle_before(&pool, first.0 + 1), "a sequence reads it");
    reader.release(&mut pool);
}

#[test]
fn eviction_gives_up_the_checkpoints_of_the_pages_it_takes_and_counts_the_rounds() {
    let mut pool = PagePool::new(8, PER_PAGE);
    let mut cache = cache(1);
    let hashes = three_pages(&mut cache, &mut pool);
    assert!(cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut cache);
    // The chain goes from its end: the last page takes its checkpoint, and
    // its place is free for the next one.
    let given = cache.evict(&mut pool, 1);
    assert_eq!((given.pages, given.checkpoints), (1, 1));
    assert_eq!(cache.evictions, 1);
    assert!(cache.save(5, hashes[1], Owner(1), false).taken);
    let (copies, _) = written(&mut cache);
    assert_eq!(copies, [StateCopy { kind: StateCopyKind::Save, slot: 5, place: 0 }]);
    assert_eq!(cache.evict(&mut pool, 5).pages, 2, "two pages are left");
    assert_eq!(cache.evict(&mut pool, 5).pages, 0);
    assert_eq!(cache.evictions, 2, "an eviction that found nothing is not one");
    assert_eq!(pool.free_pages(), 8);
}

// --- the levels in RAM and on SSD, and the allowance of the books ------

use std::time::Duration;

use crate::exec::{Clock, ExecError, StepMeta, StepOutput};
use crate::testing::TestMachine;

const PLENTY: u64 = 64 << 30;
/// A checkpoint, and the share of a page on the one device, which takes
/// a block in RAM.
const STATE: u64 = 16 << 10;
const PAGE: u64 = ares_store::BLOCK as u64;

/// A cache with a level on SSD in a directory of its own, for a model
/// whose checkpoints take [`STATE`] bytes, with a budget of four places
/// and the floor of pages, in books that follow a machine whose
/// available memory the test sets.
struct Following {
    cache: Cache,
    pool: PagePool,
    hashes: Vec<ChainHash>,
    ram: PinnedRam,
    machine: TestMachine,
    dir: std::path::PathBuf,
    /// The writer stands still at its next record while this is shut.
    gate: Arc<Gate>,
    /// The steps that have run, for a weighing.
    steps: u64,
}

/// A drive that a test makes stand still and go on.
struct Gate {
    /// The records the writer may still write.
    open_for: std::sync::Mutex<usize>,
    changed: std::sync::Condvar,
    /// How often the writer came to it.
    came: std::sync::atomic::AtomicUsize,
    /// Set to true when the writer comes for the record after this many: the stop is over then.
    stop_over: std::sync::Mutex<Option<(usize, Arc<std::sync::atomic::AtomicBool>)>>,
    /// How long each record takes, in microseconds.
    takes: std::sync::atomic::AtomicU64,
}

impl Default for Gate {
    fn default() -> Self {
        let (changed, came, takes) = Default::default();
        Self {
            open_for: std::sync::Mutex::new(usize::MAX),
            changed,
            came,
            stop_over: Default::default(),
            takes,
        }
    }
}

impl Gate {
    fn shut(&self, shut: bool) {
        self.open_for(if shut { 0 } else { usize::MAX });
    }

    /// The writer writes `records` more and then stands still.
    fn open_for(&self, records: usize) {
        *self.open_for.lock().unwrap_or_else(|e| e.into_inner()) = records;
        self.changed.notify_all();
    }

    /// The writer's side of it.
    fn pass(&self) {
        let came = self.came.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let stop = self.stop_over.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((after, flag)) = stop.as_ref()
            && came > *after
        {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
        drop(stop);
        let open = self.open_for.lock().unwrap_or_else(|e| e.into_inner());
        let mut open = self.changed.wait_while(open, |open| *open == 0).unwrap();
        *open = if *open == usize::MAX { *open } else { *open - 1 };
        drop(open);
        let takes = self.takes.load(std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(Duration::from_micros(takes));
    }

    fn each_takes(&self, takes: Duration) {
        self.takes.store(takes.as_micros() as u64, std::sync::atomic::Ordering::SeqCst);
    }

    /// Sets `flag` once the writer has finished `after` records and comes for the next.
    fn stop_over_after(&self, after: usize, flag: Arc<std::sync::atomic::AtomicBool>) {
        *self.stop_over.lock().unwrap_or_else(|e| e.into_inner()) = Some((after, flag));
    }

    /// Waits until the writer came for the `n`th time: that record cannot be taken back any
    /// more.
    fn begun(&self, n: usize) {
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while self.came.load(std::sync::atomic::Ordering::SeqCst) < n {
            assert!(std::time::Instant::now() < deadline, "the writer never came");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Following {
    fn new(tag: &str) -> Self {
        Self::with(tag, true, 4 * STATE + RESERVE * PAGE)
    }

    fn with(tag: &str, ssd: bool, budget: u64) -> Self {
        // A text of one page is deep enough to be written.
        Self::with_least(tag, ssd, budget, PER_PAGE)
    }

    /// [`Following::with`] whose level on SSD writes texts of `least` cells.
    fn with_least(tag: &str, ssd: bool, budget: u64, least: u32) -> Self {
        // As patient as the tests' own deadlines: a loaded machine does not exhaust it.
        let patience = Duration::from_secs(20);
        Self::shaped(tag, ssd, budget, |ssd| SsdConfig { min_cells: least, patience, ..ssd })
    }

    /// A drive that stands still from the start ([`Gate`]) under a cache that never waits for
    /// it: what it decides then depends on no clock.
    fn on_a_drive_that_stands_still(tag: &str, budget: u64) -> Self {
        let f = Self::shaped(tag, true, budget, |ssd| SsdConfig {
            min_cells: PER_PAGE,
            patience: Duration::ZERO,
            ..ssd
        });
        f.gate.shut(true);
        f
    }

    fn shaped(
        tag: &str,
        ssd: bool,
        budget: u64,
        shape: impl FnOnce(SsdConfig) -> SsdConfig,
    ) -> Self {
        let dir =
            std::env::temp_dir().join(format!("ares-cache-following-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let machine = TestMachine::new(PLENTY);
        let gate = Arc::new(Gate::default());
        let ram = PinnedRam::following(1 << 30, machine.machine());
        let durable = Durable {
            fingerprint: b"cache tests".to_vec(),
            page_bytes: vec![64],
            state_bytes: vec![STATE],
            settle_cells: 0,
        };
        let config = RuntimeConfig {
            cells_per_page: PER_PAGE,
            cache_ram: budget,
            ssd: ssd.then(|| shape(SsdConfig::new(&dir, 1 << 30))).map(|ssd| {
                let gate = gate.clone();
                let before_write = Some(super::SsdGate(Arc::new(move || gate.pass())));
                SsdConfig { before_write, ..ssd }
            }),
            ..RuntimeConfig::default()
        };
        let spec =
            PrefixCache { checkpoint_bytes: vec![STATE], tails_per_slot: None, chunk_bytes: 0 };
        let mut cache = Cache::new("m", &spec, Some(&durable), &config);
        cache.floor = 2;
        let mut cache = cache.with_ram(Some(ram.clone()));
        assert!(cache.ssd_problem.is_none(), "{:?}", cache.ssd_problem);
        let mut pool = PagePool::new(64, PER_PAGE);
        let hashes = three_pages(&mut cache, &mut pool);
        Self { cache, pool, hashes, ram, machine, dir, gate, steps: 0 }
    }

    /// Text `i` of three pages, which the index holds and nobody else.
    fn text(&mut self, i: u32) -> Vec<ChainHash> {
        let tokens: Vec<u64> = (0..12).map(|t| 1000 * (u64::from(i) + 1) + t).collect();
        let mut chain = self.cache.chain(&tokens);
        let mut seq = Sequence::new();
        seq.append(&mut self.pool, 12).unwrap();
        let pool = &mut self.pool;
        self.cache.index.publish(pool, &mut seq, &mut chain, &tokens, 12, Priority::NORMAL);
        seq.release(&mut self.pool);
        chain.hashes().to_vec()
    }

    /// A request of text `i`, `pages` full pages long, that ended: the index holds its pages
    /// and the cache knows it ended ([`Cache::ended`]).
    fn ended(&mut self, i: u32, pages: usize) -> Vec<ChainHash> {
        let cells = pages * PER_PAGE as usize;
        let tokens: Vec<u64> =
            (0..cells as u64).map(|t| 100_000 * (u64::from(i) + 1) + t).collect();
        let mut chain = self.cache.chain(&tokens);
        let mut seq = Sequence::new();
        seq.append(&mut self.pool, cells as u64).unwrap();
        let pool = &mut self.pool;
        self.cache.index.publish(
            pool,
            &mut seq,
            &mut chain,
            &tokens,
            cells as u64,
            Priority::NORMAL,
        );
        seq.release(&mut self.pool);
        self.cache.request_started();
        self.cache.ended(chain.hashes(), None, self.steps);
        chain.hashes().to_vec()
    }

    /// [`Following::ended`] with a checkpoint at the text's end, from which its next turn goes on.
    fn turn(&mut self, i: u32, pages: usize) -> Vec<ChainHash> {
        let hashes = self.ended(i, pages);
        let saved = self.cache.save(0, *hashes.last().unwrap(), Owner(u64::from(i)), false);
        assert!(saved.taken, "a place for text {i}");
        written(&mut self.cache);
        hashes
    }

    /// The cache weighs its conversations: a row takes a millisecond to read, and the prompts
    /// that are read now still take `prompts` steps.
    fn weigh(&mut self, prompts: f64) -> crate::ram::Kept {
        self.cache
            .weigh(&self.pool, &Steps { ran: self.steps, prompts, a_row: 1e-3, running: vec![] });
        self.ram.kept()
    }

    /// A tier of experts that wants all the limit leaves, whose bytes spare a step `slots` (bytes
    /// and seconds a byte) and take `drive` seconds a byte to read.
    fn tier(&self, slots: &[(u64, f64)], drive: f64) {
        self.ram.want_experts(self.ram.limit(), 0);
        self.ram.set_experts_worth(Some(crate::ExpertsWorth { slots: slots.into(), drive }));
    }

    /// The pool pages of the pages of `hashes` the index holds.
    fn pages_of(&self, hashes: &[ChainHash]) -> Vec<PageId> {
        hashes
            .iter()
            .filter_map(|hash| self.cache.index.page(*hash).map(|(page, ..)| page))
            .collect()
    }

    /// The devices give up every page nobody holds: into RAM.
    fn all_into_ram(&mut self, devices: &mut Devices) {
        self.cache.evict(&mut self.pool, u32::MAX);
        self.cache.settle_leaving(&mut self.pool, devices);
    }

    /// Pumps the levels against `devices`, and returns what they were
    /// asked to carry out.
    fn pumped(&mut self, devices: &mut Devices) -> Vec<(TransferKind, u32)> {
        devices.asked.clear();
        self.cache.pump(&mut self.pool, devices);
        std::mem::take(&mut devices.asked)
    }

    fn trimmed(&mut self, devices: &mut Devices) -> u32 {
        self.cache.trim(&mut self.pool, devices)
    }

    /// Trims, pumps and waits for the writer until nothing more is written: far pages the drive
    /// lacks leave once they are written (#331), as the conductor's loop has them go.
    fn settled(&mut self, devices: &mut Devices) -> u32 {
        let mut dropped = self.trimmed(devices);
        for _ in 0..100 {
            let asked = self.pumped(devices);
            self.written();
            dropped += self.trimmed(devices);
            if !asked.iter().any(|(kind, _)| *kind == TransferKind::PageOut) {
                return dropped;
            }
        }
        panic!("the far pages are written and go");
    }

    /// Waits until the writer has written what it was given.
    fn written(&mut self) -> SsdCounters {
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            let counters = self.cache.ssd_counters();
            if counters.pending == 0 {
                return counters;
            }
            assert!(std::time::Instant::now() < deadline, "the writer is stuck: {counters:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn folder(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("ares-cache-following-{tag}-{}", std::process::id()))
}

/// A cache like [`Following::shaped`] whose checkpoints take `state` bytes and whose books follow
/// `machine` with `limit` and `floor` places, for tests that control the machine and the limit themselves. The `machine` field is
/// only for tests of the shared watch.
fn following_on(
    dir: std::path::PathBuf,
    machine: &Arc<crate::ram::Machine>,
    limit: u64,
    budget: u64,
    floor: u32,
    state: u64,
    shape: impl FnOnce(SsdConfig) -> SsdConfig,
) -> Following {
    let _ = std::fs::remove_dir_all(&dir);
    let gate = Arc::new(Gate::default());
    let ram = PinnedRam::following(limit, machine);
    let durable = Durable {
        fingerprint: b"cache tests".to_vec(),
        page_bytes: vec![64],
        state_bytes: vec![state],
        settle_cells: 0,
    };
    let config = RuntimeConfig {
        cells_per_page: PER_PAGE,
        cache_ram: budget,
        ssd: Some(shape(SsdConfig::new(&dir, 1 << 30))).map(|ssd| {
            let gate = gate.clone();
            let before_write = Some(super::SsdGate(Arc::new(move || gate.pass())));
            SsdConfig { before_write, ..ssd }
        }),
        ..RuntimeConfig::default()
    };
    let spec = PrefixCache { checkpoint_bytes: vec![state], tails_per_slot: None, chunk_bytes: 0 };
    let mut cache = Cache::new("m", &spec, Some(&durable), &config);
    cache.floor = floor;
    let mut cache = cache.with_ram(Some(ram.clone()));
    assert!(cache.ssd_problem.is_none(), "{:?}", cache.ssd_problem);
    let mut pool = PagePool::new(64, PER_PAGE);
    let hashes = three_pages(&mut cache, &mut pool);
    Following { cache, pool, hashes, ram, machine: TestMachine::new(PLENTY), dir, gate, steps: 0 }
}

/// Opening a store waits for its own late writer and for no other.
#[test]
fn opening_a_store_waits_for_its_own_late_writer() {
    let [own, _other] = ["own", "other"].map(|name| {
        let mut f = Following::with(&format!("late-{name}"), true, 16 * STATE + 64 * PAGE);
        two_turns(&mut f, 0);
        f.gate.shut(true);
        let ends = f.cache.stop_ends();
        let late = f.cache.drain(&mut f.pool, &mut Devices::default(), ends);
        late.expect("a level on SSD").leave();
        f
    });
    let dir = own.dir.clone();
    let (opened, result) = std::sync::mpsc::channel();
    let opening = std::thread::spawn(move || {
        let durable = Durable {
            fingerprint: b"cache tests".to_vec(),
            page_bytes: vec![64],
            state_bytes: vec![STATE],
            settle_cells: 0,
        };
        let config = RuntimeConfig {
            cells_per_page: PER_PAGE,
            ssd: Some(SsdConfig::new(&dir, 1 << 30)),
            ..RuntimeConfig::default()
        };
        let spec =
            PrefixCache { checkpoint_bytes: vec![STATE], tails_per_slot: None, chunk_bytes: 0 };
        opened.send(Cache::new("m", &spec, Some(&durable), &config).ssd_problem).unwrap();
    });
    let soon = result.recv_timeout(Duration::from_millis(150));
    assert!(soon.is_err(), "the store was opened while its late writer had it");
    own.gate.shut(false);
    assert_eq!(result.recv_timeout(Duration::from_secs(60)).unwrap(), None);
    opening.join().unwrap();
}

/// The stop makes more buffers for checkpoints than the plan of the RAM counts only within the
/// engine's limit and above the headroom of the machine, and none when the machine does not say
/// what it has.
#[test]
fn the_stop_makes_more_buffers_only_where_there_is_room() {
    // The headroom stays what it is, however fast memory goes.
    let rule = crate::ram::Rule { most: 0, ..crate::ram::Rule::default() };
    let silent =
        Arc::new(crate::ram::Machine::new(rule, || -> Option<u64> { None }, || Duration::ZERO));
    for (room, most) in [("plenty", 6), ("machine", 5), ("limit", 4), ("silent", 3)] {
        let shape = |ssd| SsdConfig { min_cells: PER_PAGE, ..ssd };
        let machine = TestMachine::with_rule(PLENTY, rule);
        let follows = if room == "silent" { &silent } else { machine.machine() };
        let budget = 16 * STATE + 64 * PAGE;
        let mut f = following_on(
            folder(&format!("more-{room}")),
            follows,
            1 << 30,
            budget,
            6,
            STATE,
            shape,
        );
        for i in 0..3 {
            two_turns(&mut f, i);
        }
        f.all_into_ram(&mut Devices::default());
        match room {
            "machine" => machine.has(machine.machine().headroom() + 2 * STATE + PAGE),
            "limit" => f.ram.set_limit(f.ram.used() + STATE + PAGE),
            _ => {}
        }
        f.gate.shut(true);
        let gate = f.gate.clone();
        let opens = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            gate.shut(false);
        });
        f.cache.drain_all(&mut f.pool, &mut Devices::default());
        opens.join().unwrap();
        let counters = f.cache.ssd_counters();
        assert_eq!(counters.transit_bytes / STATE, most, "{room}");
        assert_eq!(counters.store_states, 6, "{room}");
    }
}

impl Drop for Following {
    fn drop(&mut self) {
        // The writer ends only once it may write what it has.
        self.gate.shut(false);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Devices that write down the transfers they are asked for. A page that
/// leaves holds its number; a page that comes in must hold the number of
/// the page it left from; a checkpoint is whatever its place holds.
#[derive(Default)]
struct Devices {
    asked: Vec<(TransferKind, u32)>,
    /// Which page of the pool each page that came in had left from.
    came: Vec<(u32, u32)>,
    /// Makes the next transfer fail, as a device whose transfer does not run.
    fail_next: bool,
}

impl Executor for Devices {
    fn devices(&self) -> usize {
        1
    }

    fn clock(&self) -> Clock {
        Clock::new()
    }

    fn record(&mut self) -> &mut [u8] {
        &mut []
    }

    fn dispatch(&mut self, _: &StepMeta) -> Result<(), ExecError> {
        Ok(())
    }

    fn collect(&mut self, _: Duration, _: &mut StepOutput) -> Result<crate::Woke, ExecError> {
        Ok(crate::Woke::Spinning)
    }

    fn device_wakes(&self) -> crate::WakeCounts {
        crate::WakeCounts::default()
    }

    fn transfer(&mut self, batch: &mut [Transfer]) -> Result<(), ExecError> {
        if std::mem::take(&mut self.fail_next) {
            return Err(ExecError::Device { device: 0, message: "injected failure".into() });
        }
        for transfer in batch {
            self.asked.push((transfer.kind, transfer.object));
            if let TransferKind::PageMove { .. } = transfer.kind {
                transfer.ok = true;
                continue;
            }
            let part = &mut transfer.parts[0];
            match transfer.kind {
                TransferKind::PageOut => {
                    part.mem[..4].copy_from_slice(&transfer.object.to_le_bytes());
                    (part.len, part.tag) = (64, 1);
                }
                TransferKind::PageIn => {
                    let from = u32::from_le_bytes(part.mem[..4].try_into().unwrap());
                    self.came.push((transfer.object, from));
                }
                TransferKind::StateOut => (part.len, part.tag) = (part.mem.len(), 2),
                TransferKind::StateIn | TransferKind::PageMove { .. } => {}
            }
            transfer.ok = true;
        }
        Ok(())
    }

    fn shutdown(&mut self) {}
}

fn of(asked: &[(TransferKind, u32)], kind: TransferKind) -> Vec<u32> {
    asked.iter().filter(|(k, _)| *k == kind).map(|(_, object)| *object).collect()
}

#[test]
fn the_cache_keeps_its_floor_when_the_machine_has_no_room() {
    let f = Following::new("floor");
    assert_eq!(f.ram.cache_allowance(), 4 * STATE + RESERVE * PAGE, "all of the budget");
    f.machine.has(0);
    assert_eq!(f.ram.cache_allowance(), 2 * STATE + RESERVE * PAGE, "two places and the pages");
    let mut f = f;
    // Checkpoints are still taken, in the two places (#198), and the third
    // takes the place of the first.
    assert!(f.cache.save(0, f.hashes[0], Owner(1), false).taken);
    let second = f.cache.save(1, f.hashes[1], Owner(1), false);
    assert_eq!((second.taken, second.dropped), (true, 0));
    let third = f.cache.save(2, f.hashes[2], Owner(1), false);
    assert_eq!((third.taken, third.dropped), (true, 1));
    assert_eq!(f.cache.index.checkpoint(f.hashes[0]), None);
    assert!(f.cache.index.checkpoint(f.hashes[1]).is_some());
    assert!(f.cache.index.checkpoint(f.hashes[2]).is_some());
    // The first never ran its save: it had nothing to write.
    assert_eq!(f.cache.ssd_counters().states_skipped, 1);

    // Without a level on SSD the floor is the two places, without pages:
    // the same books still let checkpoints be taken, and the third takes
    // the place of one.
    let config =
        RuntimeConfig { cells_per_page: PER_PAGE, cache_ram: 400, ..RuntimeConfig::default() };
    let spec = PrefixCache { checkpoint_bytes: vec![100], tails_per_slot: None, chunk_bytes: 0 };
    let mut plain = Cache::new("m", &spec, None, &config);
    plain.floor = 2;
    let mut plain = plain.with_ram(Some(f.ram.clone()));
    assert_eq!(f.ram.cache_allowance(), 200, "two places");
    let hashes = three_pages(&mut plain, &mut f.pool);
    assert!(plain.save(0, hashes[0], Owner(1), false).taken);
    assert!(plain.save(1, hashes[1], Owner(1), false).taken);
    let third = plain.save(2, hashes[2], Owner(1), false);
    assert_eq!((third.taken, third.dropped), (true, 1));
}

#[test]
fn a_checkpoint_goes_to_the_drive_when_it_leaves_ram_and_not_while_ram_holds_it() {
    let mut f = Following::new("leave");
    let mut devices = Devices::default();
    // One request's checkpoints: none is left behind by another.
    assert!(f.cache.save(0, f.hashes[0], Owner(1), false).taken);
    assert!(f.cache.save(1, f.hashes[1], Owner(1), false).taken);
    assert!(f.cache.save(2, f.hashes[2], Owner(1), false).taken);
    assert_eq!(written(&mut f.cache).0.len(), 3);
    // RAM holds both: nothing goes to the drive.
    let asked = f.pumped(&mut devices);
    assert!(of(&asked, TransferKind::StateOut).is_empty(), "{asked:?}");
    assert_eq!(f.written().states_written, 0);

    // The machine runs short: the floor is two places. One checkpoint goes,
    // and leaves its place for the drive before the place is called unused.
    f.machine.has(0);
    assert_eq!(f.trimmed(&mut devices), 1);
    let out = of(&devices.asked, TransferKind::StateOut);
    assert_eq!(out.len(), 1, "{:?}", devices.asked);
    assert_eq!(f.written().states_written, 1);
    assert!(!f.ram.place_is_live(out[0]), "unused once it has left");
    assert!((0..3).filter(|place| *place != out[0]).all(|place| f.ram.place_is_live(place)));

    // A checkpoint that a later request has left behind is written when it
    // goes too: a client that asks the earlier turn again resumes there (#90).
    let mut f = Following::new("behind");
    let mut devices = Devices::default();
    // A root, which goes last, takes the second place of the floor.
    assert!(f.cache.save(2, f.hashes[0], Owner(3), true).taken);
    assert!(f.cache.save(0, f.hashes[1], Owner(1), false).taken);
    assert!(f.cache.save(1, f.hashes[2], Owner(2), false).taken);
    written(&mut f.cache);
    f.machine.has(0);
    assert_eq!(f.trimmed(&mut devices), 1);
    assert_eq!(of(&devices.asked, TransferKind::StateOut).len(), 1, "{:?}", devices.asked);
    assert_eq!(f.cache.index.checkpoint(f.hashes[1]), None, "the one left behind went");
    assert_eq!(f.written().states_written, 1);
}

#[test]
fn an_end_state_the_index_gives_up_is_not_written() {
    let mut f = Following::new("end");
    let mut devices = Devices::default();
    // A request's anchor and its end state.
    assert!(f.cache.save(0, f.hashes[1], Owner(1), false).taken);
    assert!(f.cache.save_end(1, f.hashes[2], Owner(1)).taken);
    written(&mut f.cache);
    // The index gives both up: the anchor goes to the drive, where a turn
    // asked again finds it; the end state, which the next turn passes or
    // parts before, does not.
    assert!(f.cache.give_up_checkpoint());
    assert!(f.cache.give_up_checkpoint());
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert_eq!(f.written().states_written, 1);
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(ssd.stored(Kind::State, f.hashes[1]));
    assert!(!ssd.stored(Kind::State, f.hashes[2]));
}

#[test]
fn the_stop_writes_no_checkpoint_that_later_requests_left_behind() {
    let mut f = Following::new("stop");
    let mut devices = Devices::default();
    // Two turns of a conversation: the second leaves the first one's
    // checkpoint behind. While the engine serves, it would go to the drive
    // as the index gives it up; the stop writes only the second's, so that
    // an unload takes no longer than it did before #90.
    assert!(f.cache.save(0, f.hashes[1], Owner(1), false).taken);
    assert!(f.cache.save(1, f.hashes[2], Owner(2), false).taken);
    written(&mut f.cache);
    f.cache.drain_all(&mut f.pool, &mut devices);
    assert_eq!(of(&devices.asked, TransferKind::StateOut).len(), 1, "{:?}", devices.asked);
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(ssd.stored(Kind::State, f.hashes[2]));
    assert!(!ssd.stored(Kind::State, f.hashes[1]));
}

#[test]
fn the_stop_writes_of_ram_only_the_checkpoints_it_wrote_before_90() {
    // Two turns of a conversation in RAM: the second leaves the first one's
    // checkpoint behind. The stop writes the second's only (review 2 of #90:
    // nothing failed with the RAM half of the rule undone).
    let mut f = Following::new("stop-ram");
    let mut devices = Devices::default();
    assert!(f.cache.save(0, f.hashes[1], Owner(1), false).taken);
    assert!(f.cache.save(1, f.hashes[2], Owner(2), false).taken);
    written(&mut f.cache);
    f.all_into_ram(&mut devices);
    assert_eq!(f.cache.in_ram.as_ref().unwrap().checkpoints(), 2);
    devices.asked.clear();
    f.cache.drain_all(&mut f.pool, &mut devices);
    assert_eq!(of(&devices.asked, TransferKind::StateOut).len(), 1, "{:?}", devices.asked);
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(ssd.stored(Kind::State, f.hashes[2]));
    assert!(!ssd.stored(Kind::State, f.hashes[1]));

    // A checkpoint of a text the drive keeps because a long sequence went
    // through it, which itself lies shallower than the drive's least text:
    // written while the engine serves, as it leaves RAM, but not at the stop.
    let budget = 4 * STATE + RESERVE * PAGE;
    let mut f = Following::with_least("stop-shallow", true, budget, 3 * PER_PAGE);
    let mut devices = Devices::default();
    let tokens: Vec<u64> = (0..12).collect();
    let chain = f.cache.chain(&tokens);
    f.cache.note(Owner(1), &chain, 12, true);
    assert!(f.cache.save(0, f.hashes[1], Owner(1), false).taken);
    written(&mut f.cache);
    f.all_into_ram(&mut devices);
    let held = f.cache.in_ram.as_ref().unwrap().get(f.hashes[1]).and_then(|e| e.checkpoint);
    assert!(held.is_some_and(|held| held.worth && !held.at_stop), "{held:?}");
    devices.asked.clear();
    f.cache.drain_all(&mut f.pool, &mut devices);
    assert!(of(&devices.asked, TransferKind::StateOut).is_empty(), "{:?}", devices.asked);
}

#[test]
fn a_short_text_s_checkpoint_is_written_once_a_prompt_long_enough_shares_it() {
    // The drive keeps texts of three pages. A conversation of two pages: its
    // anchor is not written ahead, nor when the index gives it up; it waits
    // in a spare buffer (the warm-up at load wrote one of 112.6 MiB on
    // Flash-Next, review 2 of #90).
    let mut f = Following::with_least("short", true, STATE, 3 * PER_PAGE);
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[1], Owner(1), false).taken);
    written(&mut f.cache);
    let asked = f.pumped(&mut devices);
    assert!(of(&asked, TransferKind::StateOut).is_empty(), "{asked:?}");
    assert!(f.cache.give_up_checkpoint());
    let asked = f.pumped(&mut devices);
    assert_eq!(of(&asked, TransferKind::StateOut).len(), 1, "into a buffer: {asked:?}");
    let counters = f.written();
    assert_eq!((counters.states_written, counters.states_skipped), (0, 0));

    // The agent's next turn shares its text with a prompt long enough (and
    // resumes elsewhere: here it parts after the first page): it goes to the
    // drive, where the first turn asked again finds it (#90).
    let tokens: Vec<u64> = (0..4).chain(500..509).collect();
    let chain = f.cache.chain(&tokens);
    f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    f.pumped(&mut devices);
    assert_eq!(f.written().states_written, 1);
    assert!(f.cache.ssd.as_ref().unwrap().stored(Kind::State, hashes[1]));
}

#[test]
fn while_a_prompt_waits_the_writer_holds_checkpoints_back() {
    // The writes of #90 slowed the prompt they fell into on a drive that also
    // holds the model (review 2 of #90): they wait until no prompt does.
    let mut f = Following::new("hold");
    let mut devices = Devices::default();
    assert!(f.cache.save(0, f.hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    f.cache.hold_writes(true);
    assert!(f.cache.give_up_checkpoint());
    let asked = f.pumped(&mut devices);
    assert_eq!(of(&asked, TransferKind::StateOut).len(), 1, "copied out of its place at once");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.ssd_counters().states_held == 0 {
        assert!(std::time::Instant::now() < deadline, "the writer did not hold it");
        std::thread::sleep(Duration::from_millis(1));
    }
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_written, counters.pending), (0, 1));

    // More checkpoints leave than the writer has buffers: it lets what it
    // holds go, as before the hold, so that an engine whose prompts never
    // stop writes what it wrote before and nothing waits longer.
    for slot in 0..2 {
        let hash = f.text(slot + 1)[2];
        assert!(f.cache.save(slot, hash, Owner(2 + u64::from(slot)), false).taken);
        written(&mut f.cache);
        assert!(f.cache.give_up_checkpoint());
        f.pumped(&mut devices);
    }
    let last = f.text(3)[2];
    assert!(f.cache.save(0, last, Owner(5), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    f.pumped(&mut devices);
    // Two went for want of buffers. The other two went with them when the last found no buffer
    // (`Cache::state_room` ends the hold); where the writer had given one back, they wait on.
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.ssd_counters().states_written < 2 {
        let counters = f.cache.ssd_counters();
        assert!(std::time::Instant::now() < deadline, "the writer lets none go: {counters:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    // The prompt ends.
    f.cache.hold_writes(false);
    let counters = f.written();
    assert_eq!((counters.states_written, counters.states_skipped), (4, 0));
}

#[test]
fn a_checkpoint_comes_back_from_the_buffer_it_was_written_from() {
    // A chat's next question resumes from the anchor that was written ahead
    // while the reply was computed: it takes it from the buffer, without a
    // read (review 2 of #90).
    let mut f = Following::new("kept");
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    f.pumped(&mut devices);
    assert_eq!(f.written().states_written, 1);
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(probe.found.computing.map(|(hash, _)| hash), Some(hashes[2]));
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the checkpoint did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(f.cache.index.checkpoint(hashes[2]).is_some(), "it hangs on its page");
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_kept, counters.states_read), (1, 0));

    // Once another checkpoint was written after it, it comes from the drive.
    let mut f = Following::new("kept-gone");
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    f.pumped(&mut devices);
    f.written();
    let other = f.text(1)[2];
    assert!(f.cache.save(0, other, Owner(2), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    f.pumped(&mut devices);
    assert_eq!(f.written().states_written, 2);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(probe.found.computing.map(|(hash, _)| hash), Some(hashes[2]));
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the checkpoint did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_kept, counters.states_read), (0, 1));
}

#[test]
fn a_checkpoint_that_leaves_as_the_hold_ends_is_written_after_those_held_back() {
    // A checkpoint held back while a prompt was computed, and another that leaves as the hold
    // ends: the writer writes them in the order they left, so the buffer of the one written last
    // keeps the one that left last, which the next turn wants back. Until 2026-12-07 the writer
    // wrote the second at once, ahead of the first, and the next turn read it from the drive
    // (`ssd::a_short_text_s_checkpoint_...` failed now and then, CI run 47833921234).
    let mut f = Following::new("held-order");
    let mut devices = Devices::default();
    let first = f.hashes[2];
    assert!(f.cache.save(0, first, Owner(1), false).taken);
    written(&mut f.cache);
    f.cache.hold_writes(true);
    assert!(f.cache.give_up_checkpoint());
    f.pumped(&mut devices);
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.ssd_counters().states_held == 0 {
        assert!(std::time::Instant::now() < deadline, "the writer did not hold it");
        std::thread::sleep(Duration::from_millis(1));
    }
    let hashes = f.text(1);
    assert!(f.cache.save(0, hashes[2], Owner(2), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    // The hold ends, and the second goes to the writer at once.
    f.cache.hold_writes(false);
    f.pumped(&mut devices);
    assert_eq!(f.written().states_written, 2);

    let tokens: Vec<u64> = (0..13).map(|t| 2000 + t).collect();
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(probe.found.computing.map(|(hash, _)| hash), Some(hashes[2]));
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the checkpoint did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(f.cache.index.checkpoint(hashes[2]).is_some(), "it hangs on its page");
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_kept, counters.states_read), (1, 0));
}

#[test]
fn a_checkpoint_that_found_no_writer_buffer_is_not_marked_stored() {
    let mut f = Following::new("not-written");
    let mut devices = Devices::default();
    let hash = f.hashes[2];
    assert!(f.cache.save(0, hash, Owner(1), false).taken);
    written(&mut f.cache);
    // The pages leave the devices into RAM, the checkpoint hanging on its page.
    f.cache.evict(&mut f.pool, 3);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    devices.asked.clear();

    f.cache.clean(Item::Checkpoint, hash);
    let out = f.cache.states_out.pop().expect("a checkpoint on its way out");
    let stored = |f: &Following| {
        f.cache.in_ram.as_ref().unwrap().get(hash).unwrap().checkpoint.unwrap().stored
    };
    assert!(stored(&f), "clean marks it queued");
    // No writer buffer was free: the write did not happen, so the checkpoint
    // must become dirty again and be retried later.
    f.cache.state_not_written(out);
    assert!(!stored(&f), "the failed write clears stored");
    f.cache.clean(Item::Checkpoint, hash);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert_eq!(of(&devices.asked, TransferKind::StateOut), [out.place]);
    assert_eq!(f.written().states_written, 1);
}

#[test]
fn a_checkpoint_whose_transfer_fails_is_not_marked_stored() {
    let mut f = Following::new("transfer-failed");
    let mut devices = Devices::default();
    let hash = f.hashes[2];
    assert!(f.cache.save(0, hash, Owner(1), false).taken);
    written(&mut f.cache);
    // The pages leave the devices into RAM, the checkpoint hanging on its page.
    f.cache.evict(&mut f.pool, 3);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    devices.asked.clear();

    f.cache.clean(Item::Checkpoint, hash);
    let stored = |f: &Following| {
        f.cache.in_ram.as_ref().unwrap().get(hash).unwrap().checkpoint.unwrap().stored
    };
    assert!(stored(&f), "clean marks it queued");
    // The device fails the transfer that would take the checkpoint out of its
    // place: the checkpoint becomes dirty again and is retried later.
    devices.fail_next = true;
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert!(!stored(&f), "the failed transfer clears stored");
    assert_eq!(f.cache.ssd_counters().states_skipped, 1);
    f.cache.clean(Item::Checkpoint, hash);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert_eq!(of(&devices.asked, TransferKind::StateOut).len(), 1);
    assert_eq!(f.written().states_written, 1);
}

#[test]
fn a_checkpoint_given_up_before_its_save_ran_is_neither_saved_nor_written() {
    let mut f = Following::new("unsaved");
    let mut devices = Devices::default();
    // A sequence reaches three page boundaries in the same step: three saves
    // wait for the next record.
    assert!(f.cache.save(0, f.hashes[0], Owner(1), false).taken);
    assert!(f.cache.save(1, f.hashes[1], Owner(1), false).taken);
    assert!(f.cache.save(2, f.hashes[2], Owner(1), false).taken);
    // The machine runs short before that record is written: the cache
    // keeps the two places of its floor and gives the other checkpoint up.
    f.machine.has(0);
    assert_eq!(f.trimmed(&mut devices), 1);
    assert!(of(&devices.asked, TransferKind::StateOut).is_empty(), "nothing to read");
    assert_eq!(f.cache.ssd_counters().states_skipped, 1);
    let (copies, _) = written(&mut f.cache);
    assert_eq!(copies.len(), 2, "the record carries the two saves that are left");
    let saved: Vec<u32> = copies.iter().map(|copy| copy.place).collect();
    let gone = (0..3).find(|place| !saved.contains(place)).unwrap();
    assert!(!f.ram.place_is_live(gone) && saved.iter().all(|p| f.ram.place_is_live(*p)));
}

#[test]
fn a_page_that_leaves_the_devices_goes_to_ram_and_comes_back_from_there() {
    let mut f = Following::new("pages");
    let mut devices = Devices::default();
    assert!(f.cache.save(0, f.hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    // The pool gives all three pages up: they are copied out before the
    // next record, the last one with its checkpoint, which stays put.
    let place = f.cache.index.checkpoint(f.hashes[2]).unwrap();
    let given = f.cache.evict(&mut f.pool, 3);
    assert_eq!((given.pages, given.checkpoints), (3, 0));
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    let out = of(&devices.asked, TransferKind::PageOut);
    assert_eq!(out.len(), 3);
    let ram = f.cache.ram_counters();
    assert_eq!((ram.pages, ram.pages_in, ram.checkpoints), (3, 3, 1));
    assert_eq!(f.cache.index.len(), 0);
    // Nothing is written while RAM holds them.
    f.pumped(&mut devices);
    assert_eq!(f.written().pages_written, 0);

    // The text again: its pages come back from RAM when it arrives, into
    // pages of the pool, with the checkpoint in the place it had.
    devices.asked.clear();
    let mut pool = std::mem::replace(&mut f.pool, PagePool::new(1, PER_PAGE));
    let probe = f.cache.probe(&mut pool, Some(&mut devices), &chain, &tokens);
    f.pool = pool;
    assert_eq!(probe.found.pages.len(), 3);
    assert_eq!(probe.resume.restore, Some(place));
    assert_eq!(probe.resume.replay, 12..12);
    assert_eq!(of(&devices.asked, TransferKind::PageIn).len(), 3);
    let copies: Vec<u32> = devices.came.iter().map(|(_, from)| *from).collect();
    let mut left = out.clone();
    left.sort_unstable();
    let mut came = copies.clone();
    came.sort_unstable();
    assert_eq!(came, left, "each page came from the copy of one that left");
    assert_eq!(f.cache.ram_counters().pages_read, 3);
    // RAM keeps its copies: when the pages leave again, nothing is copied.
    devices.asked.clear();
    f.cache.evict(&mut f.pool, 3);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert!(devices.asked.is_empty(), "{:?}", devices.asked);
    assert_eq!(f.cache.ram_counters().checkpoints, 1);
}

/// Publishes three pages of a chain whose root is extended by `lora_key` and returns its
/// tokens and page names.
fn lora_chain(f: &mut Following, lora_key: &[u64]) -> (Vec<u64>, Vec<ChainHash>) {
    let tokens: Vec<u64> = (0..13).collect();
    let mut chain = f.cache.chain_for(&tokens, lora_key);
    let mut seq = Sequence::new();
    seq.append(&mut f.pool, 12).unwrap();
    let pool = &mut f.pool;
    f.cache.index.publish(pool, &mut seq, &mut chain, &tokens, 12, Priority::NORMAL);
    seq.release(&mut f.pool);
    (tokens, chain.hashes().to_vec())
}

#[test]
fn a_lora_chains_pages_come_back_from_ram_and_the_drive() {
    let key = [0xA5A5_0001u64, 0x5A5A_0002];
    // The tier in RAM: the chain root is extended by the LoRA key, not the model's root.
    let mut f = Following::with("lora-ram", false, 4 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    f.cache.index.clear(&mut f.pool);
    let (tokens, hashes) = lora_chain(&mut f, &key);
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    f.cache.evict(&mut f.pool, 3);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert_eq!(f.cache.index.len(), 0);
    assert_eq!(f.cache.ram_counters().pages, 3);
    let chain = f.cache.chain_for(&tokens, &key);
    devices.asked.clear();
    let mut pool = std::mem::replace(&mut f.pool, PagePool::new(1, PER_PAGE));
    let probe = f.cache.probe(&mut pool, Some(&mut devices), &chain, &tokens);
    f.pool = pool;
    assert_eq!(probe.found.pages.len(), 3, "RAM brought the LoRA chain's pages back");
    assert_eq!(of(&devices.asked, TransferKind::PageIn).len(), 3);
    assert_eq!(f.cache.index.len(), 3);

    // The drive: the pages leave RAM for the store, then come back into a fresh pool under the
    // same LoRA chain root.
    let mut f = Following::new("lora-drive");
    let mut devices = Devices::default();
    f.cache.index.clear(&mut f.pool);
    let (tokens, hashes) = lora_chain(&mut f, &key);
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    for i in 1..10 {
        f.text(i);
    }
    f.all_into_ram(&mut devices);
    f.machine.has(0);
    for _ in 0..3 {
        f.trimmed(&mut devices);
        f.written();
        f.pumped(&mut devices);
    }
    assert!(f.cache.in_ram.as_ref().is_some_and(|ram| ram.get(hashes[0]).is_none()));
    let chain = f.cache.chain_for(&tokens, &key);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert!(probe.found.computing.is_some(), "the LoRA run is brought back from the drive");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the LoRA run did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(f.cache.ssd_counters().imports_cut, 0, "the LoRA run came whole");
    f.cache.release_landed(&mut f.pool);
    let again = f.cache.probe(&mut f.pool, None, &chain, &tokens);
    assert_eq!(again.found.pages.len(), 3, "the LoRA chain's pages entered the index");
}

#[test]
fn ram_writes_a_checkpoint_ahead_only_once_its_save_has_run() {
    // Room for the floor and four pages more: RAM writes what is beyond its reserve.
    let mut f = Following::with("unsaved-ahead", true, STATE + RESERVE * PAGE + 4 * PAGE);
    let mut devices = Devices::default();
    // A request's end state at its last page waits for the next record, and the devices give
    // the pages up before that record: into RAM, the checkpoint still in its place.
    assert!(f.cache.save(0, f.hashes[2], Owner(1), false).taken);
    f.all_into_ram(&mut devices);
    let asked = f.pumped(&mut devices);
    let out = of(&asked, TransferKind::StateOut);
    assert!(out.is_empty(), "the place holds no state yet: {asked:?}");
    assert!(f.written().pages_written > 0, "the pages went ahead of it");
    // Once the record has run, it goes too.
    written(&mut f.cache);
    let asked = f.pumped(&mut devices);
    assert_eq!(of(&asked, TransferKind::StateOut).len(), 1, "{asked:?}");
    assert_eq!(f.written().states_written, 1);
}

#[test]
fn a_page_that_finds_no_room_in_ram_counts_as_dropped_only_when_the_drive_lacks_it() {
    let mut f = Following::new("lost");
    let mut devices = Devices::default();
    // Text 0 goes into RAM and from there to the drive; text 1 stays on the devices.
    let stored = f.text(0);
    f.all_into_ram(&mut devices);
    for hash in &stored {
        f.cache.clean(Item::Page, *hash);
    }
    assert_eq!(f.written().pages_written, 3);
    let only_here = f.text(1);
    // A page of each leaves the devices and finds no room in RAM, as happens on a machine
    // that has room for the floor alone while the floor's buffers are with the readers and
    // the writer: only the one the drive lacks is dropped unwritten.
    let leaving = |hashes: &[ChainHash]| Leaving {
        page: PageId(0),
        hash: hashes[1],
        parent: hashes[0],
        depth: 2,
        tail: None,
        checkpoint: None,
        worth: true,
    };
    f.cache.lost(leaving(&stored));
    assert_eq!(f.cache.ram_counters().pages_dropped, 0, "the drive has it");
    f.cache.lost(leaving(&only_here));
    assert_eq!(f.cache.ram_counters().pages_dropped, 1, "the drive lacks it");
}

#[test]
fn what_leaves_ram_goes_to_the_drive_and_without_one_it_is_dropped() {
    for ssd in [true, false] {
        let mut f = Following::with(&format!("shrink-{ssd}"), ssd, 4 * STATE + 64 * PAGE);
        let mut devices = Devices::default();
        for i in 0..10 {
            f.text(i);
        }
        f.all_into_ram(&mut devices);
        assert_eq!(f.cache.ram_counters().pages, 33);
        assert_eq!(f.ram.cache_pages(), 33 * PAGE);
        assert_eq!(f.written().pages_written, 0, "nothing while RAM holds them");
        // The machine has no room: RAM keeps its floor of pages with a
        // level on SSD, and what goes is written before its memory goes;
        // without one it is dropped at once, down to what the two
        // checkpoint places hold while no checkpoint uses them.
        f.machine.has(0);
        f.trimmed(&mut devices);
        match ssd {
            true => {
                let floor = 2 * STATE + RESERVE * PAGE;
                let written = f.written();
                assert!(written.pages_written >= 33 - floor / PAGE, "{written:?}");
                assert!(written.bytes_written >= written.pages_written * PAGE);
                f.pumped(&mut devices);
                f.trimmed(&mut devices);
                assert!(f.ram.cache_pages() <= floor, "{}", f.ram.cache_pages());
                assert_eq!(f.cache.ram_counters().pages_dropped, 0);
            }
            false => {
                assert!(f.ram.cache_pages() <= 2 * STATE, "{}", f.ram.cache_pages());
                assert_eq!(f.cache.ram_counters().pages, f.ram.cache_pages() / PAGE);
            }
        }
    }
}

#[test]
fn far_pages_that_find_no_room_in_ram_are_dropped_without_waiting_for_the_drive() {
    // RAM holds the one place and the reserve of pages that pass through it; the
    // model keeps the pages from page 3 on in host memory, so every text's pages
    // are far: once only the index holds them they rank as prompt cache, the
    // lowest user of the RAM, and leave the devices at the next trim. Their texts are
    // too short for the drive here (`far_pages_due_on_the_drive_are_written_ahead...`
    // has those).
    let mut f = Following::with_least("far", true, STATE + RESERVE * PAGE, 64 * PER_PAGE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    let texts = 12;
    for i in 0..texts {
        f.text(i);
    }
    let far = 3 * u64::from(texts);
    assert!(far > RESERVE, "more far pages than RAM has room for");
    f.trimmed(&mut devices);
    // As many far pages left as the allowance needs: what RAM had room for
    // went there, the rest was dropped at once. None of them waited for the
    // writer to make room in RAM (a wait each, while the next request waits
    // for the conductor), which would have taken more of them into RAM.
    let ram = f.cache.ram_counters();
    let still = f.ram.context_cached() / PAGE;
    assert!(f.cache.held() <= f.cache.allowance());
    assert_eq!(ram.pages_in + ram.pages_dropped + still, far, "{ram:?}");
    assert!(ram.pages_in <= RESERVE, "{ram:?}");
    assert_eq!(of(&devices.asked, TransferKind::PageOut).len() as u64, ram.pages_in);
    assert_eq!(f.written().pages_written, 0, "nothing of them went to the drive");
}

#[test]
fn far_pages_due_on_the_drive_are_written_ahead_and_go_once_they_are_there() {
    // #331: the far pages of an older conversation were given up unwritten although the drive
    // had room (a running request takes them, and nothing may wait for the writer there; the
    // trim dropped what RAM had no room for). They are the prompt cache's pages in RAM: the
    // pump writes them ahead through the buffers RAM has room for, never waiting, the ends of
    // their texts first, and the trim gives them up once the drive has them.
    let mut f = Following::with("far-ahead", true, STATE + RESERVE * PAGE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    for i in 0..12 {
        f.text(i);
    }
    f.trimmed(&mut devices);
    // Nothing was dropped: what RAM had no room for stays until it is written.
    assert_eq!(f.cache.ram_counters().pages_dropped, 0);
    let cached = f.ram.context_cached();
    let mut rounds = 0;
    while f.cache.held() > f.cache.allowance() {
        let asked = f.pumped(&mut devices);
        assert!(
            of(&asked, TransferKind::PageOut).len() <= RESERVE as usize / 2,
            "half the floor at most is with the writer: {asked:?}"
        );
        f.written();
        f.trimmed(&mut devices);
        rounds += 1;
        assert!(rounds < 100, "the far pages are written and go");
    }
    let written = f.written();
    let ram = f.cache.ram_counters();
    assert!(written.pages_written > 0, "{written:?}");
    assert_eq!(ram.pages_dropped, 0, "{ram:?}");
    assert!(f.cache.held() <= f.cache.allowance());
    // Every far page that left was written first; the newest conversation stays.
    let left = (cached - f.ram.context_cached()) / PAGE;
    assert!(left > 0 && written.pages_written >= left, "{left} {written:?} {ram:?}");
    // Only as many as had to go were written: the rest waits until it must go.
    assert!(f.ram.context_cached() > f.ram.context_kept(), "unkept far pages stay");
    let before = f.written().pages_written;
    for _ in 0..4 {
        assert!(of(&f.pumped(&mut devices), TransferKind::PageOut).is_empty());
        f.trimmed(&mut devices);
    }
    assert_eq!(f.written().pages_written, before, "nothing more is written while all fits");
    // A request runs and takes a page's room: from then on every far page due on the drive is
    // written ahead, the conversation kept above the tier's last, as the request may take them
    // next; when it takes them all, nothing more is lost.
    let mut running = Sequence::new();
    running.append(&mut f.pool, 1).unwrap();
    f.cache.give_way(&mut f.pool, &mut devices, PAGE);
    let dropped = f.cache.ram_counters().pages_dropped;
    assert!(dropped <= 1, "one page's room at most: {dropped}");
    while f.pumped(&mut devices).iter().any(|(kind, _)| *kind == TransferKind::PageOut) {
        f.written();
    }
    f.cache.give_way(&mut f.pool, &mut devices, u64::MAX);
    assert_eq!(f.ram.context_cached(), 0);
    assert_eq!(f.cache.ram_counters().pages_dropped, dropped);
    running.release(&mut f.pool);
}

#[test]
fn a_running_request_takes_as_many_far_pages_as_it_needs_those_the_drive_has_first() {
    // #331: giving way took every far page the cache held, unwritten, for a request that
    // needed one piece of a far pool. It takes what goes for nothing first, then the ends of
    // older texts, the conversations kept above the tier last, and only as much as is short.
    let mut f = Following::with("far-short", true, 2 * STATE + RESERVE * PAGE + 64 * PAGE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    // Without a checkpoint no turn goes on from it: it ranks below the tier.
    let older = f.ended(1, 6);
    let newer = f.turn(2, 6);
    f.weigh(0.0);
    f.trimmed(&mut devices);
    let kept = f.ram.context_kept();
    assert_eq!(kept, 6 * PAGE, "the newer conversation is kept");
    let cached = f.ram.context_cached();
    let mut running = Sequence::new();
    running.append(&mut f.pool, 1).unwrap();
    let (_, gone) = f.cache.give_way(&mut f.pool, &mut devices, 2 * PAGE);
    assert!(gone);
    assert_eq!(f.ram.context_cached(), cached - 2 * PAGE, "two pages for two pages short");
    assert_eq!(f.ram.context_kept(), kept, "the older text's went");
    assert_eq!(f.pages_of(&older).len(), 4, "from its end");
    assert_eq!(f.pages_of(&newer).len(), 6);
    // Room was short: what is due on the drive is written ahead while the request runs, and
    // the older text's pages go for nothing next, before the kept one's.
    while f.pumped(&mut devices).iter().any(|(kind, _)| *kind == TransferKind::PageOut) {
        f.written();
    }
    f.cache.give_way(&mut f.pool, &mut devices, 4 * PAGE);
    assert_eq!(f.ram.context_kept(), kept);
    assert!(f.pages_of(&older).is_empty());
    assert_eq!(f.cache.ram_counters().pages_dropped, 2, "the two before they were written");
    running.release(&mut f.pool);
}

#[test]
fn far_pages_the_pool_gives_up_next_are_written_ahead_whosever_they_are() {
    // A pool that is nearly full takes its pages from the conversations it holds, those above the
    // tier of experts too, as a prompt comes; what the drive lacks of them would be lost (found by
    // `a_conversation_with_far_pages_comes_back_from_ssd_beside_a_hungry_tier` under load: more
    // than one conversation ranks above the tier since #501).
    let mut f = Following::with("pool-next", true, 8 * STATE + (RESERVE + 64) * PAGE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    let older = f.turn(1, 20);
    f.turn(2, 20);
    f.weigh(0.0);
    assert_eq!(f.ram.kept().conversations, 2);
    f.trimmed(&mut devices);
    let out = |f: &mut Following, devices: &mut Devices| -> Vec<PageId> {
        let asked = f.pumped(devices);
        f.written();
        of(&asked, TransferKind::PageOut).into_iter().map(PageId).collect()
    };
    // 43 of its 64 pages are taken: room for the next 16 is there.
    assert!(out(&mut f, &mut devices).is_empty(), "nothing goes soon");
    f.turn(3, 10);
    f.weigh(0.0);
    f.trimmed(&mut devices);
    // Eleven are left: the next five it gives up are the fixture's three near pages, which wait
    // for their buffers, and the end of the older text.
    let mut end = f.pages_of(&older)[18..].to_vec();
    let mut went = out(&mut f, &mut devices);
    end.sort_unstable();
    went.sort_unstable();
    assert_eq!(went, end);
    assert!(out(&mut f, &mut devices).is_empty(), "once");
}

/// What a byte of a far page spares a turn that is certain: its four cells, a millisecond each.
const SPARED: f64 = 4e-3 / PAGE as f64;

#[test]
fn every_conversation_that_spares_more_than_the_experts_it_displaces_is_kept() {
    // #501: only the conversation used last ranked above the tier of experts, so that agents that
    // took turns read their texts again.
    let mut f = Following::with("several", false, 8 * STATE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    let long = f.turn(1, 20);
    f.steps = 64;
    let side = f.turn(2, 2);
    // Two requests ago and 64 steps away the long one spares a sixty-fourth of half of its rows a
    // step; the experts spare a little less.
    f.tier(&[(1 << 30, SPARED / 2.0 / 64.0 * 0.99)], 0.0);
    let kept = f.weigh(0.0);
    assert_eq!((kept.conversations, kept.cells, kept.far), (2, 88, 22 * PAGE));
    assert_eq!(kept.own, 0, "the floor has room for both checkpoints");
    f.trimmed(&mut devices);
    assert_eq!((f.pages_of(&long).len(), f.pages_of(&side).len()), (20, 2));
    // The tier may hold all but them.
    f.ram.set_context_target(f.ram.context_cached());
    assert_eq!(f.ram.experts_allowance(), f.ram.limit() - 22 * PAGE - 2 * STATE);
    // They spare a little more: the long one gives way, the side request, used just now, stays.
    f.tier(&[(1 << 30, SPARED / 2.0 / 64.0 * 1.01)], 0.0);
    let kept = f.weigh(0.0);
    assert_eq!((kept.conversations, kept.far), (1, 2 * PAGE));
    f.trimmed(&mut devices);
    assert_eq!((f.pages_of(&long).len(), f.pages_of(&side).len()), (0, 2));
    // As long again, and three requests that had no use of it, and it goes too.
    f.tier(&[(1 << 30, SPARED / 4.0 / 64.0 * 1.01)], 0.0);
    f.steps = 128;
    (0..3).for_each(|_| f.cache.request_started());
    assert_eq!(f.weigh(0.0).conversations, 0);
    f.trimmed(&mut devices);
    assert_eq!(f.ram.context_cached(), 0);
}

#[test]
fn a_conversation_gives_way_to_a_long_prompt_that_reads_the_experts_from_the_drive() {
    // A prompt that cannot use the conversation reads the experts it displaces from the drive at
    // every step: it stays only while its next turn is spared more than all of that.
    let mut f = Following::with("long-prompt", false, 8 * STATE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    let text = f.turn(1, 20);
    f.tier(&[(1 << 30, 1e-12)], SPARED / 200.0);
    assert_eq!(f.weigh(0.0).conversations, 1);
    // Another prompt starts, which makes the turn half as likely, and takes 90 steps; or 110.
    f.cache.request_started();
    assert_eq!(f.weigh(90.0).conversations, 1);
    f.trimmed(&mut devices);
    assert_eq!(f.pages_of(&text).len(), 20);
    assert_eq!(f.weigh(110.0).conversations, 0);
    f.trimmed(&mut devices);
    assert!(f.pages_of(&text).is_empty());
    // Not where the tier has all it wants beside the conversation: nothing is displaced.
    let text = f.turn(2, 20);
    f.ram.want_experts(1 << 20, 0);
    f.cache.request_started();
    assert_eq!(f.weigh(110.0).conversations, 1);
    f.trimmed(&mut devices);
    assert_eq!(f.pages_of(&text).len(), 20);
}

#[test]
fn the_conversation_of_483_gives_way_to_a_cold_prompt_on_a_slow_drive_alone() {
    // 908 544 tokens in 3.83 GiB of RAM, read at 1 872 tokens a second, beside a cold prompt of
    // 1 046 603 in steps of 32 768: 243 s are spared, at the odds of one request since, against 32
    // reads of 3.83 GiB. Bytes are a thousandth here, and seconds a byte a thousand times.
    for (gigabytes_a_second, stays) in [(0.25, 0), (0.45, 0), (0.6, 1), (3.0, 1)] {
        let mut f = Following::with("issue-483", false, 8 * STATE);
        f.cache.far = Some(FarPages { first: 3, page_bytes: 4_112_000 / 60 });
        f.turn(1, 60);
        let drive = 1e3 / (gigabytes_a_second * 1e9);
        f.tier(&[(1 << 29, 0.3 * drive), (1 << 29, 0.03 * drive)], drive);
        f.cache.request_started();
        let a_row = 908_544.0 / 1_872.0 / f64::from(60 * PER_PAGE);
        let prompts = 1_046_603.0 / 32_768.0;
        f.cache.weigh(&f.pool, &Steps { ran: f.steps, prompts, a_row, running: vec![] });
        assert_eq!(f.ram.kept().conversations, stays, "{gigabytes_a_second} GB/s");
    }
}

#[test]
fn a_trim_gives_up_whole_chunks_and_no_checkpoint_in_vain() {
    // Ten conversations: the floor's two places in a chunk of their own, then two chunks of four.
    // Room for six is left. Three of the four worth least lie in the second chunk and one in the
    // third: with those four gone the memory of none is free. The second chunk goes, and no more.
    let mut f = Following::with("chunks", false, 16 * STATE);
    let _places = f.ram.place_chunks(None, STATE, 16, 4 * STATE as usize);
    let mut devices = Devices::default();
    let texts: Vec<Vec<ChainHash>> = ([10, 10, 1, 1, 1, 3, 1, 5, 4, 3].into_iter().enumerate())
        .map(|(i, pages)| f.turn(i as u32, pages))
        .collect();
    f.ram.want_experts(f.ram.limit() - 6 * STATE, 0);
    f.trimmed(&mut devices);
    let left = (texts.iter())
        .filter(|text| f.cache.index.checkpoint(*text.last().unwrap()).is_some())
        .count();
    assert_eq!(left, 6);
    assert_eq!(f.cache.places_held(), 6 * STATE);
}

#[test]
fn conversations_kept_above_the_tier_keep_the_chunks_their_checkpoints_lie_in() {
    // Ten texts: the floor's two places in a chunk of their own, then two chunks of four. Three of
    // the texts come back, one from each chunk. Counted as three places side by side they were kept
    // in two chunks, and the trim took the end of one of them (#483).
    let mut f = Following::with("kept-chunks", false, 16 * STATE);
    let _places = f.ram.place_chunks(None, STATE, 16, 4 * STATE as usize);
    let mut devices = Devices::default();
    let ends: Vec<ChainHash> = (0..10).map(|i| *f.turn(i, 4).last().unwrap()).collect();
    let kept = [ends[0], ends[3], ends[8]];
    f.cache.ended.retain(|ended| kept.contains(ended.pages.last().unwrap()));
    f.tier(&[(1 << 30, 1e-12)], 0.0);
    let now = f.weigh(0.0);
    assert_eq!((now.conversations, now.own), (3, 8 * STATE));
    f.trimmed(&mut devices);
    assert!(kept.iter().all(|end| f.cache.index.checkpoint(*end).is_some()));
    assert!(!f.cache.weighing_is_due(f.steps));
}

#[test]
fn a_long_prompt_gets_places_inside_it_that_spare_more_than_the_experts() {
    // A prompt read at 2 700 tokens a second in steps of 32 768, with checkpoints of 120 MB: how
    // many beyond the floor's by its length and the drive. Bytes are scaled to the test's.
    let places = |rows: u32, gigabytes_a_second: f64| {
        let mut f = Following::with("inside", false, 32 * STATE);
        let drive = 120e6 / STATE as f64 / (gigabytes_a_second * 1e9);
        f.tier(&[(1 << 29, 0.3 * drive), (1 << 29, 0.03 * drive)], drive);
        let running = |f: &mut Following, cells: u32| {
            f.cache.turn_starts(Owner(1), cells, &[]);
            let prompts = f64::from(cells) / 32_768.0;
            let running =
                vec![Running { owner: Owner(1), reads: true, away: prompts, step_rows: 32_768.0 }];
            Steps { ran: f.steps, prompts, a_row: 1.0 / 2_700.0, running }
        };
        f.cache.policy.prompt_interval = 8_192;
        let steps = running(&mut f, rows);
        f.cache.weigh(&f.pool, &steps);
        f.ram.kept().own / STATE
    };
    assert_eq!(places(12_000, 3.0), 0, "closer than checkpoints are taken");
    assert_eq!(places(100_000, 3.0), 3);
    assert_eq!(places(1_046_603, 3.0), 3);
    assert_eq!(places(1_046_603, 7.0), 6, "a fast drive");
    assert_eq!(places(1_046_603, 0.1), 0, "a slow drive");
}

#[test]
fn the_tier_is_asked_for_the_places_inside_a_prompt_beside_those_of_kept_texts() {
    // The tier holds all the room, and seven places inside the prompt are worth more than it. Six
    // texts are kept, four of them beyond the floor's two places: until now those counted as the
    // granted ones, and the tier was asked for three.
    for texts in [0, 1, 6] {
        let mut f = Following::with("inside-asked", false, 32 * STATE);
        let _places = f.ram.place_chunks(None, STATE, 32, STATE as usize);
        (0..texts).for_each(|i| drop(f.turn(i, 4)));
        let used: Vec<u32> = f.cache.places_in_use().collect();
        f.ram.hold_places(&used).unwrap();
        f.cache.policy.prompt_interval = 8;
        f.tier(&[(1 << 30, 1e-12)], 1e-12);
        f.ram.book_experts(f.ram.unbooked()).unwrap();
        f.cache.turn_starts(Owner(90), 64, &[]);
        let running = vec![Running { owner: Owner(90), reads: true, away: 1.0, step_rows: 16.0 }];
        f.cache.weigh(&f.pool, &Steps { ran: f.steps, prompts: 4.0, a_row: 1e-3, running });
        assert_eq!((f.ram.kept().conversations, f.cache.weighed.inside), (texts, 7));
        let free = 2u64.saturating_sub(u64::from(texts));
        assert_eq!(f.cache.floor_lacks(), (7 + free) * STATE, "{texts} texts");
    }
}

#[test]
fn places_inside_a_prompt_that_fitted_beside_the_experts_go_when_the_prompt_takes_the_room() {
    // Experts worth more than any place want all but the room of ten: eight places beyond the
    // floor's two fit beside them. Then the K and V of the prompt take the room of six.
    let mut f = Following::with("inside-room", false, 32 * STATE);
    f.cache.policy.prompt_interval = 8;
    f.ram.want_experts(f.ram.limit() - 10 * STATE, 0);
    f.ram.set_experts_worth(Some(crate::ExpertsWorth {
        slots: [(1 << 30, 1.0)].into(),
        drive: 1.0,
    }));
    f.cache.turn_starts(Owner(1), 1_000, &[]);
    let weigh = |f: &mut Following| {
        let running = vec![Running { owner: Owner(1), reads: true, away: 1.0, step_rows: 100.0 }];
        f.cache.weigh(&f.pool, &Steps { ran: f.steps, prompts: 1.0, a_row: 1e-3, running });
        f.ram.kept().own / STATE
    };
    assert_eq!(weigh(&mut f), 8);
    assert!(!f.cache.weighing_is_due(f.steps));
    f.ram.book_context(6 * STATE).unwrap();
    assert!(f.cache.weighing_is_due(f.steps));
    assert_eq!(weigh(&mut f), 2);
    assert!(!f.cache.weighing_is_due(f.steps));
}

#[test]
fn places_inside_a_prompt_that_share_chunks_are_not_weighed_at_every_step() {
    // Places in chunks of four beside experts worth more than any of them, in the room of three to
    // eleven. Counted one by one they were granted a part of a chunk, whose rest found no room.
    for room in 3..12 {
        let mut f = Following::with("inside-chunks", false, 32 * STATE);
        let _places = f.ram.place_chunks(None, STATE, 32, 4 * STATE as usize);
        f.cache.policy.prompt_interval = 8;
        f.ram.want_experts(f.ram.limit() - room * STATE, 0);
        f.ram.set_experts_worth(Some(crate::ExpertsWorth {
            slots: [(1 << 30, 1.0)].into(),
            drive: 1.0,
        }));
        f.cache.turn_starts(Owner(1), 1_000, &[]);
        let running = vec![Running { owner: Owner(1), reads: true, away: 1.0, step_rows: 100.0 }];
        f.cache.weigh(&f.pool, &Steps { ran: f.steps, prompts: 1.0, a_row: 1e-3, running });
        assert!(!f.cache.weighing_is_due(f.steps), "room for {room} places");
    }
}

#[test]
fn places_inside_a_prompt_leave_the_room_of_the_slots_a_kept_conversation_ranks_below() {
    // Of the tier all but the room of fourteen places spares more than the text that is kept, and
    // less than places inside the prompt that is read. Weighed against the slots above themselves
    // alone, the places took room of those above the text: what is kept stayed short, and the
    // cache was weighed again at every step.
    let mut f = Following::with("inside-kept", false, 32 * STATE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    f.turn(0, 8);
    f.cache.policy.prompt_interval = 8;
    let above = f.ram.limit() - 14 * STATE;
    f.tier(&[(above, 25e-3 / STATE as f64), (14 * STATE, 1e-15)], 0.0);
    f.cache.turn_starts(Owner(9), 100_000, &[]);
    let running = vec![Running { owner: Owner(9), reads: true, away: 1.0, step_rows: 1e6 }];
    f.cache.weigh(&f.pool, &Steps { ran: f.steps, prompts: 0.0, a_row: 1e-3, running });
    assert_eq!((f.ram.kept().conversations, f.ram.kept().before), (1, above));
    assert_eq!(f.cache.weighed.inside, 10);
    assert!(!f.cache.weighing_is_due(f.steps));
}

#[test]
fn a_conversation_pays_for_its_checkpoint_too() {
    // Six short texts beyond a floor of two places: a page of four rows and a checkpoint of four
    // pages each. The bytes of the pages alone made each of them look five times its worth.
    for (slot, kept) in [(0.19, 6), (0.21, 2)] {
        let mut f = Following::with("own-room", false, 16 * STATE);
        f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
        (0..6).for_each(|i| drop(f.turn(i, 1)));
        // Each turn is certain, and the experts spare a little less or more than a text does over
        // the five pages it holds.
        let texts: Vec<ChainHash> = f.cache.ended.iter().map(|ended| ended.pages[0]).collect();
        for (i, text) in texts.into_iter().enumerate() {
            f.cache.wants(Owner(100 + i as u64), Some(text));
        }
        f.tier(&[(1 << 30, SPARED * slot)], 0.0);
        let now = f.weigh(0.0);
        assert_eq!(now.conversations, kept, "experts that spare {slot} of a page of rows");
        assert_eq!((now.far, now.own), (u64::from(kept) * PAGE, u64::from(kept - 2) * STATE));
    }
}

#[test]
fn where_all_k_and_v_lie_in_vram_a_conversation_is_its_checkpoint() {
    // A mixture with a short context has no far pages. Each conversation then seemed to hold a
    // byte, and no prompt ever displaced one.
    let mut f = Following::with("near", false, 40 * STATE);
    (0..12).for_each(|i| drop(f.turn(i, 1)));
    f.steps = 1000;
    f.tier(&[(1 << 30, SPARED * 1e-5)], SPARED * 0.01);
    let kept = f.weigh(50.0);
    assert_eq!((kept.conversations, kept.own), (2, 0), "those of the floor cost nothing");
    // With no prompt to read, all are worth the little that such experts spare.
    assert_eq!(f.weigh(0.0).conversations, 12);
}

#[test]
fn an_idle_model_gives_its_conversations_back_when_the_machine_runs_short() {
    // The clock of the weighing is the steps, which stand still in an idle model: another program
    // that needed memory found four conversations locked until the next request.
    let mut f = Following::with("idle", false, 16 * STATE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    f.ram.book_checkpoints(2 * STATE).unwrap();
    (0..4).for_each(|i| drop(f.turn(i, 15)));
    f.tier(&[(1 << 30, 1e-12)], 0.0);
    assert_eq!(f.weigh(0.0).conversations, 4);
    f.trimmed(&mut devices);
    assert_eq!((f.ram.context_cached(), f.ram.context_kept()), (60 * PAGE, 60 * PAGE));
    assert!(!f.cache.weighing_is_due(f.steps));
    // Two conversations' room is asked for: the ones worth least go, with no step in between. The
    // first look sees how fast the others grew, which moves the headroom.
    f.machine.has(f.machine.machine().headroom());
    f.machine.has(f.machine.machine().headroom() - 30 * PAGE);
    assert!(f.cache.weighing_is_due(f.steps));
    assert_eq!(f.weigh(0.0).conversations, 2);
    f.trimmed(&mut devices);
    assert_eq!(f.ram.context_cached(), 30 * PAGE);
    assert!(!f.cache.weighing_is_due(f.steps));
    // It has nothing left at all: no conversation is precious.
    f.machine.has(0);
    assert!(f.cache.weighing_is_due(f.steps));
    assert_eq!(f.weigh(0.0).conversations, 0);
    f.trimmed(&mut devices);
    assert_eq!(f.ram.context_cached(), 0);
}

#[test]
fn a_conversation_on_the_drive_is_worth_the_time_to_read_it_back() {
    // With `--cache` a conversation comes back from the drive: it gives way to experts that a
    // conversation that is read again would outrank. One too short for the drive is read again.
    for (least, stays) in [(PER_PAGE, false), (200, true)] {
        let mut f = Following::with_least("worth-drive", true, 8 * STATE + RESERVE * PAGE, least);
        f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
        let mut devices = Devices::default();
        let text = f.turn(1, 20);
        // It takes a fiftieth of the time to read it back, its checkpoint with it.
        let drive = 80e-3 / 50.0 / (20 * PAGE + STATE) as f64;
        f.tier(&[(1 << 30, SPARED / 10.0)], drive);
        assert_eq!(f.weigh(0.0).conversations, u32::from(stays), "texts of {least} cells");
        f.settled(&mut devices);
        // Some of its pages may use what the floor's places leave.
        assert_eq!(f.pages_of(&text).len() == 20, stays);
        let written = f.written();
        assert_eq!(written.pages_written > 0, !stays, "{written:?}");
    }
}

#[test]
fn a_conversation_a_request_waits_for_is_kept_whatever_its_age() {
    let mut f = Following::with("awaited", false, 8 * STATE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let text = f.turn(1, 20);
    f.steps = 1000;
    (0..9).for_each(|_| f.cache.request_started());
    f.tier(&[(1 << 30, SPARED / 2.0)], 0.0);
    assert_eq!(f.weigh(0.0).conversations, 0);
    f.cache.wants(Owner(7), text.last().copied());
    assert_eq!(f.weigh(0.0).conversations, 1);
}

#[test]
fn the_far_pages_only_the_cache_holds_give_way_to_the_tier_of_experts() {
    // The owner's order (#200): the prompt cache gives way first, its far K and V too. A
    // tier of experts that wants all the limit leaves (the 35B at `--ram 8G`) leaves the
    // cache its floor of two places and no far page: they leave the devices at the next trim.
    // From 2026-11-25 the floor kept the far pages of one request from the tier, with every
    // page but page 0 in RAM a whole conversation's. The conversation used last is the one
    // exception (#246, the next test).
    let mut f = Following::with("keep", true, STATE + RESERVE * PAGE + 64 * PAGE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let mut devices = Devices::default();
    for i in 0..12 {
        f.text(i);
    }
    f.trimmed(&mut devices);
    assert!(f.ram.context_cached() > 0, "the cache keeps what its allowance holds");
    // The tier wants all the room there is: the far pages go, once the drive has them (#331).
    f.ram.want_experts(f.ram.limit(), 0);
    f.settled(&mut devices);
    // The floor's places, which no checkpoint uses here, keep a few; so does the conversation
    // used last (it ranks above the tier).
    let kept = f.ram.context_cached() - f.ram.context_kept();
    assert!(kept <= 2 * STATE, "the tier takes their room: {kept}");
    assert!(f.cache.held() <= f.cache.allowance());
}

#[test]
fn the_saves_of_a_step_whose_room_was_taken_are_given_up_before_it_runs() {
    // The places of a step's checkpoints take their memory as the step is handed over, in
    // room the limit had free when the cache took them. The K and V beyond VRAM of running
    // sequences, locked just before the record is written, outrank the prompt cache and can
    // take that room (2026-11-25, Flash-Next at `--ram 8G`: the step's lock of its one place
    // failed, and with it the engine): the saves go then, those inside the step first, until
    // what the others lock fits.
    let mut f = Following::with("fit", false, 4 * STATE);
    // The places lie in chunks of one place each, booked as a copy first
    // writes them, as the host executor's are.
    let _places = f.ram.place_chunks(None, STATE, 64, STATE as usize);
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    let place = f
        .cache
        .reserve(Incoming::Plain, Owner(1), 0)
        .0
        .expect("a place for a save inside the step");
    let mut inner = vec![crate::InnerSave { slot: 1, place, position: 5 }];
    assert_eq!(f.cache.pending_locks(), 2 * STATE);
    assert_eq!(f.cache.fit_saves(&mut inner), 0, "room enough");
    assert_eq!(inner.len(), 1);
    // Running sequences take all but one place's room, then that too.
    f.ram.require(f.ram.unbooked() - STATE).unwrap();
    assert_eq!(f.cache.fit_saves(&mut inner), 1);
    assert!(inner.is_empty(), "the save inside the step went first");
    assert_eq!(f.cache.pending_locks(), STATE);
    assert!(f.cache.index.checkpoint(hashes[2]).is_some(), "the record's save stays");
    f.ram.require(STATE).unwrap();
    assert_eq!(f.cache.fit_saves(&mut inner), 1);
    assert_eq!(f.cache.pending_locks(), 0);
    assert_eq!(f.cache.index.checkpoint(hashes[2]), None, "its checkpoint is not taken");
    assert!(written(&mut f.cache).0.is_empty(), "the record saves nothing");
}

#[test]
fn the_floor_says_what_its_places_lack_of_room() {
    // Flash-Next at `--ram 8G`, 2026-12-24: the tier of experts held the room of both places, and
    // nothing asked it for that.
    let mut f = Following::with("floor-room", false, 4 * STATE);
    let _places = f.ram.place_chunks(None, STATE, 64, STATE as usize);
    let hashes = f.hashes.clone();
    assert_eq!(f.cache.floor_lacks(), 0, "room enough");
    f.ram.require(f.ram.unbooked() - STATE).unwrap();
    assert_eq!(f.cache.floor_lacks(), STATE, "for one place of the two");
    assert!(f.cache.save(0, hashes[1], Owner(1), false).taken);
    assert_eq!(f.cache.floor_lacks(), STATE, "the save takes the room there is");
    f.ram.hold_places(&f.cache.pending_places()).unwrap();
    written(&mut f.cache);
    assert_eq!(f.cache.floor_lacks(), STATE);
    assert!(!f.cache.save(0, hashes[2], Owner(2), false).taken, "no second place");
}

#[test]
fn a_place_whose_room_goes_after_the_look_is_not_locked_and_the_next_look_gives_the_save_up() {
    // Flash-Next at `--ram 8G`, 2026-12-24: the tier of experts grew into the room between the
    // look and the step's hand-over, whose lock of the place failed the engine.
    let mut f = Following::with("fit-race", false, 4 * STATE);
    let _places = f.ram.place_chunks(None, STATE, 64, STATE as usize);
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    let mut inner = Vec::new();
    assert_eq!(f.cache.fit_saves(&mut inner), 0, "room enough");
    assert_eq!(f.cache.places_short(), None);
    f.ram.require(f.ram.unbooked()).unwrap();
    assert!(!f.cache.hold_saves(), "the room has gone");
    assert_eq!(f.cache.fit_saves(&mut inner), 1, "the next look gives the save up");
    assert_eq!(f.cache.places_short(), None);
    assert!(f.cache.hold_saves());
}

#[test]
fn a_save_that_a_restore_of_the_step_reads_names_the_restore_when_its_place_has_no_room() {
    // 2026-12-16, the 35B at `--ram 10G`: a 64K follow-up resumed from the state its
    // conversation's last turn saved with the same record, into a place whose memory was not
    // locked yet. The K and V had taken that room; `fit_saves` may not give the save up while
    // the restore reads it, so the step's lock of the place failed, and with it the engine. Now
    // the cache names what the places lack and whose restore holds them: the conductor ends
    // that request (or the tier gives the room first), and the save goes.
    let mut f = Following::with("fit-restore", false, 4 * STATE);
    let _places = f.ram.place_chunks(None, STATE, 64, STATE as usize);
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    let id = f.cache.index.checkpoint(hashes[2]).expect("the save's checkpoint");
    f.cache.restore(1, id, Owner(2));
    assert_eq!(f.cache.places_short(), None, "room enough");
    // Running sequences take all the room.
    f.ram.require(f.ram.unbooked()).unwrap();
    let mut inner = Vec::new();
    assert_eq!(f.cache.fit_saves(&mut inner), 0, "the save a restore reads stays");
    assert_eq!(f.cache.places_short(), Some((STATE, Some(1))));
    assert!(f.ram.hold_places(&f.cache.pending_places()).is_err(), "the step's lock fails");
    // The request that restores ends: its restore goes, and the save after it.
    assert!(f.cache.cancel_restore(1));
    assert_eq!(f.cache.fit_saves(&mut inner), 1);
    assert_eq!(f.cache.places_short(), None);
    assert_eq!(f.cache.pending_locks(), 0);
    f.ram.hold_places(&f.cache.pending_places()).unwrap();
}

#[test]
fn giving_way_unlocks_the_places_it_gave_up_while_the_cache_is_within_its_allowance() {
    // #197 (2026-12-06, the 35B at `--ram 15G`): a request of 121k tokens after a 30k
    // conversation was refused (507) with the prompt cache holding 14 places of 63.1 MiB. The
    // cache had given their checkpoints up for the running request's K and V, but the sweep
    // unlocks a chunk only while the cache holds more than its allowance, and it held less: the
    // chunks stayed locked, the K and V found no room, and the request ended.
    let mut f = Following::with("give-way", false, 4 * STATE);
    // The places lie in chunks of one place each, locked as the copies that use them are
    // handed to the devices, as the host executor's are.
    let _places = f.ram.place_chunks(None, STATE, 64, STATE as usize);
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    for hash in &hashes {
        assert!(f.cache.save(0, *hash, Owner(1), false).taken);
    }
    f.ram.hold_places(&f.cache.pending_places()).unwrap();
    written(&mut f.cache);
    let held = f.ram.prompt_cache();
    assert_eq!(held, 3 * STATE);
    assert!(held <= f.ram.cache_allowance(), "the cache is within its allowance");
    let (dropped, gone) = f.cache.give_way(&mut f.pool, &mut devices, u64::MAX);
    assert!(gone && dropped == 1, "{dropped}");
    assert_eq!(f.cache.index.checkpoints(), 2, "the floor keeps the newest and one more");
    assert_eq!(f.ram.prompt_cache(), 2 * STATE, "the chunk of the place that went is unlocked");
}

#[test]
fn the_floor_keeps_two_checkpoints_wherever_their_places_lie() {
    // #491, Flash-Next over two cards: the second keeps 64 bytes of a sequence's state, whose
    // places share chunks of many, and the first two places have a chunk of their own. A cache
    // that had room for more places has its two checkpoints in places 2 and 3 when the tier of
    // experts takes the rest: they hold a chunk of the small part more than places 0 and 1.
    let mut f = Following::with("floor-places", false, 4 * STATE + PAGE);
    let _large = f.ram.place_chunks(None, STATE, 64, STATE as usize);
    let _small = f.ram.place_chunks(None, 64, 64, 1024);
    f.cache.place_floor = f.ram.places_held(&[0, 1]).unwrap();
    f.ram.want_cache(5 * STATE, f.cache.place_floor, 0);
    let mut devices = Devices::default();
    let hashes = [f.hashes.clone(), f.text(1)].concat();
    for hash in &hashes[..4] {
        assert!(f.cache.save(0, *hash, Owner(1), false).taken);
    }
    f.ram.hold_places(&f.cache.pending_places()).unwrap();
    written(&mut f.cache);
    for hash in &hashes[..2] {
        let id = f.cache.index.set_checkpoint(*hash, None).unwrap().unwrap();
        f.cache.release(id);
    }
    assert_eq!(f.cache.places_in_use().collect::<Vec<_>>(), [2, 3]);
    f.machine.has(0);
    assert_eq!(f.ram.cache_allowance(), f.cache.place_floor);
    let over = f.cache.places_held() - f.cache.place_floor;
    assert!(over > 0);
    assert_eq!(f.trimmed(&mut devices), 0);
    // A running request leaves them both while they hold less than a page of its K and V
    // over the floor, and takes what is more.
    f.cache.far = Some(FarPages { first: u32::MAX, page_bytes: over + 1 });
    let (dropped, _) = f.cache.give_way(&mut f.pool, &mut devices, u64::MAX);
    assert_eq!((dropped, f.cache.index.checkpoints()), (0, 2));
    f.cache.far = Some(FarPages { first: u32::MAX, page_bytes: over });
    let (dropped, _) = f.cache.give_way(&mut f.pool, &mut devices, u64::MAX);
    assert_eq!((dropped, f.cache.index.checkpoints()), (1, 1));
}

#[test]
fn far_pages_leave_the_floor_its_place() {
    // The floor keeps two places (#198; one until 2026-12-06). Far pages that only the index
    // holds, which the floor does not keep (#200), were counted against its place (#98,
    // 2026-11-28): while the cache held less than its allowance nothing made them go, the
    // budget held no checkpoint at all, and a run that came back from the drive for a request
    // that waited found no place for its checkpoint, again and again.
    let mut f = Following::with("beyond", true, STATE + RESERVE * PAGE);
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    f.machine.has(0);
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[1], Owner(1), false).taken, "the floor's first place");
    const { assert!(3 * PAGE < STATE) };
    f.cache.far_held = 3 * PAGE;
    f.ram.set_context_cached(3 * PAGE);
    assert!(f.cache.held() + STATE > f.cache.allowance(), "the place needs the far page's room");
    assert!(f.cache.held() < f.cache.allowance(), "so the cache's trim does not make it go");
    assert!(f.cache.save(1, hashes[2], Owner(1), false).taken, "the floor's second place");
}

#[test]
fn a_request_that_grows_into_the_ram_takes_the_prompt_cache_first_then_the_tier() {
    // The owner's rule (2026-12-06): when the K and V of running sequences need RAM, the prompt
    // cache gives way first, then the tier of experts, and only as a sequence reaches the room,
    // never reserved up front; a short request beside it keeps what it has. Here a long request
    // grows page by page into a limit the tier of experts and the prompt cache fill: a history of
    // ten far pages with its checkpoints, and a short request's two far pages beside it.
    let mut f = Following::with("grows", false, 4 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let publish = |f: &mut Following, tokens: &[u64]| {
        let mut chain = f.cache.chain(tokens);
        let mut seq = Sequence::new();
        seq.append(&mut f.pool, tokens.len() as u64).unwrap();
        let (pool, len) = (&mut f.pool, tokens.len() as u64);
        f.cache.index.publish(pool, &mut seq, &mut chain, tokens, len, Priority::NORMAL);
        assert!(seq.pages().iter().all(|page| page.0 >= 3), "every page is far");
        (seq, chain.hashes().to_vec())
    };
    let (done, history) = publish(&mut f, &(5000..5040).collect::<Vec<u64>>());
    done.release(&mut f.pool);
    // Its checkpoints take both places of the floor (#198).
    assert!(f.cache.save(1, history[4], Owner(1), false).taken);
    assert!(f.cache.save(0, history[9], Owner(1), false).taken);
    written(&mut f.cache);
    // The short request runs on: its sequence holds its two pages.
    let (short, short_pages) = publish(&mut f, &(7000..7008).collect::<Vec<u64>>());
    // The limit holds the tier's want and room for 24 pages beside it.
    assert_eq!(f.ram.used(), 0);
    let room = 2 * STATE + 16 * PAGE;
    let tier = f.ram.limit() - room;
    f.ram.want_experts(tier, 0);
    f.ram.book_experts(tier).unwrap();
    // The prompt cache's floor: two places (#198).
    let floor = 2 * STATE;
    let mut booked = 0;
    let mut tier_gave_at = None;
    for long in 0..=30u64 {
        // A step: the far pools are to hold the running sequences' pages and those only the
        // prompt cache holds; the cache trims to what its allowance leaves of that, between
        // steps; the tier gives up what its allowance no longer holds (`Flow::lock_far`); the
        // pages are locked.
        let running = (2 + long) * PAGE;
        f.ram.set_context_target(running + f.ram.context_cached());
        f.trimmed(&mut devices);
        let cached = f.ram.context_cached();
        f.ram.set_context_target(running + cached);
        // What the trim gave up of the far pages is unlocked before the tier is looked at, as
        // `Flow::lock_far` unlocks the pieces no page in use lies in.
        if running + cached < booked {
            f.ram.release_context(booked - running - cached);
            booked = running + cached;
        }
        let allowance = f.ram.experts_allowance();
        if f.ram.experts() > allowance {
            tier_gave_at.get_or_insert(long);
            f.ram.release_experts(f.ram.experts() - allowance);
        }
        let want = running + cached;
        if want > booked {
            f.ram.book_context(want - booked).unwrap_or_else(|short| {
                panic!("page {long}: the K and V lack {short} bytes beside the tier and the cache")
            });
        } else {
            f.ram.release_context(booked - want);
        }
        booked = want;
        // The prompt cache gives way first: the tier keeps all it holds while the cache holds
        // more than its floor, and gives no more than the running sequences need beside it.
        let cache = f.cache.held();
        assert!(cache <= f.cache.allowance(), "page {long}: {cache}");
        if cache > floor {
            assert_eq!(f.ram.experts(), tier, "page {long}: the tier gave before the cache");
        }
        assert_eq!(f.ram.experts(), tier.min(f.ram.limit() - running - floor), "page {long}");
        // The short request beside it keeps its pages.
        assert!(short_pages.iter().all(|hash| f.cache.index.page(*hash).is_some()));
    }
    // Until the long request reached the room, nothing gave way for it.
    assert_eq!(tier_gave_at, Some(15), "the tier gave only once the cache was at its floor");
    assert!(history.iter().all(|hash| f.cache.index.page(*hash).is_none()));
    short.release(&mut f.pool);
}

#[test]
fn a_trim_keeps_no_far_page_beyond_the_deepest_checkpoint_it_keeps() {
    // #198 (2026-12-06, the 35B at `--ram 15G`, no level on SSD): a hungry tier of experts cut
    // the end of a 121k history with its checkpoint, and the trim kept 380 far pages (505 MiB)
    // in which no checkpoint lay. Every follow-up found them and replayed all of them, and the
    // tier, which outranks them, did without their RAM. The pages beyond the deepest checkpoint
    // the cache keeps go now, and a follow-up resumes from that checkpoint.
    const { assert!(4 * PAGE <= STATE) };
    let mut f = Following::with("dead-far", false, 4 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    // A history of ten pages, all of them far (the fixture's text took pages 0 to 2), with
    // checkpoints after its fifth page and at its end.
    f.cache.far = Some(FarPages { first: 3, page_bytes: PAGE });
    let tokens: Vec<u64> = (5000..5041).collect();
    let mut chain = f.cache.chain(&tokens[..40]);
    let mut seq = Sequence::new();
    seq.append(&mut f.pool, 40).unwrap();
    let pool = &mut f.pool;
    f.cache.index.publish(pool, &mut seq, &mut chain, &tokens[..40], 40, Priority::NORMAL);
    assert!(seq.pages().iter().all(|page| page.0 >= 3), "every page of the history is far");
    seq.release(&mut f.pool);
    let history = chain.hashes().to_vec();
    assert!(f.cache.save(0, history[4], Owner(1), false).taken);
    assert!(f.cache.save(0, history[9], Owner(1), false).taken);
    written(&mut f.cache);
    // Another conversation ended since, which ranks above the tier (#246): the history is prompt
    // cache.
    f.turn(50, 3);
    f.weigh(0.0);
    f.trimmed(&mut devices);
    let (newer, kept) = (3 * PAGE, f.ram.context_kept());
    assert_eq!(kept, newer, "the newer conversation's far pages");
    assert_eq!(f.ram.context_cached() - kept, 10 * PAGE, "every page leads to a checkpoint");
    // The tier of experts leaves the cache three places (the two of the history's and the newer
    // conversation's) and seven pages beside the newer one's: the cut takes pages from the end, the
    // end's checkpoint with them, until the cache is within its allowance.
    let room = f.ram.limit() - f.ram.used();
    f.ram.want_experts(room - (3 * STATE + 7 * PAGE + newer), 0);
    f.trimmed(&mut devices);
    assert_eq!(f.cache.index.checkpoint(history[9]), None, "the end went");
    assert!(f.cache.index.checkpoint(history[4]).is_some(), "the fifth page's stayed");
    let kept: Vec<bool> = history.iter().map(|hash| f.cache.index.page(*hash).is_some()).collect();
    assert_eq!(kept, [true, true, true, true, true, false, false, false, false, false]);
    assert_eq!(f.ram.context_cached() - newer, 5 * PAGE, "no page beyond the checkpoint");
    assert!(f.cache.held() <= f.cache.allowance());
    // A follow-up resumes from the fifth page's checkpoint and replays nothing.
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(probe.resume.cached_cells, 20);
    assert!(probe.resume.restore.is_some());
    assert!(probe.resume.replay.is_empty(), "{:?}", probe.resume);
}

#[test]
fn a_run_whose_import_was_cut_is_not_asked_for_by_the_next_look() {
    // A text with its checkpoint goes to the drive and leaves RAM.
    let mut f = Following::new("cut");
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    for i in 1..10 {
        f.text(i);
    }
    f.all_into_ram(&mut devices);
    f.machine.has(0);
    for _ in 0..3 {
        f.trimmed(&mut devices);
        f.written();
        f.pumped(&mut devices);
    }
    assert!(f.cache.in_ram.as_ref().is_some_and(|ram| ram.get(hashes[0]).is_none()));
    assert!(f.cache.ssd_counters().states_written > 0);

    // It comes back into a pool with no page to give: the import is cut.
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    let mut pool = PagePool::new(1, PER_PAGE);
    let mut busy = Sequence::new();
    busy.append(&mut pool, u64::from(PER_PAGE)).unwrap();
    let probe = f.cache.probe(&mut pool, Some(&mut devices), &chain, &tokens);
    assert!(probe.found.computing.is_some(), "the run is brought back");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.ssd_counters().imports_cut == 0 {
        assert!(std::time::Instant::now() < deadline, "the import neither came nor was cut");
        f.cache.pump(&mut pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    // The prompt that waited for it looks again: it goes on with what the cache has, and
    // does not wait for the same import again (#98: it waited again and again, and never
    // started). A later look asks the drive again.
    let again = f.cache.probe(&mut pool, Some(&mut devices), &chain, &tokens);
    assert!(again.found.computing.is_none(), "asked for again at once");
    let later = f.cache.probe(&mut pool, Some(&mut devices), &chain, &tokens);
    assert!(later.found.computing.is_some());
    assert_eq!(f.cache.ssd_counters().imports, 2);
    busy.release(&mut pool);
}

#[test]
fn a_prompt_waits_for_a_checkpoint_on_its_way_to_the_drive() {
    // The index gives up a checkpoint as a request ends, and the next turn
    // of the conversation comes in before anything carried it out: the probe
    // sends it to the writer and brings it back (the chat suite of review 1 of
    // #90 replayed every row from the root). It takes it back from the writer
    // when that has not begun it, and waits for it otherwise.
    let mut f = Following::new("on-its-way");
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    assert_eq!(f.cache.states_out.len(), 1);
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(probe.found.computing.map(|(hash, _)| hash), Some(hashes[2]));
    // A look while it comes waits for the same one: the drive need not have it.
    let again = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(again.found.computing, probe.found.computing);
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the checkpoint did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(f.cache.index.checkpoint(hashes[2]).is_some(), "it hangs on its page");
    let counters = f.cache.ssd_counters();
    let came = (counters.imports, counters.states_kept, counters.states_read);
    assert_eq!(came, (1, 1, 0), "without a read");
}

#[test]
fn a_checkpoint_that_came_back_alone_and_went_again_is_not_asked_for_by_the_next_look() {
    // The index gives up the checkpoint of a page the devices keep: it goes
    // to the drive (#90).
    let mut f = Following::new("alone-again");
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    assert!(f.cache.give_up_checkpoint());
    f.pumped(&mut devices);
    assert_eq!(f.written().states_written, 1);

    // A prompt of the text asks for it alone and waits for it.
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!(probe.found.computing.map(|(hash, _)| hash), Some(hashes[2]));
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the checkpoint did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(f.cache.index.checkpoint(hashes[2]).is_some(), "it hangs on its page");
    // It is the waiting prompt's until that has looked (#491).
    let other = Newcomer { what: Incoming::Reply, by: Owner(9), at: 1 << 20 };
    assert!(!f.cache.give_up_first(For::New(other)));
    f.cache.all_looked();
    // The index gives it up again before the prompt looks: the prompt goes on
    // with what the cache has, and the drive does not read it again and
    // again (the #104 kind of loop). A later look asks the drive again.
    assert!(f.cache.give_up_checkpoint());
    let again = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert!(again.found.computing.is_none(), "asked for again at once");
    assert_eq!(f.cache.ssd_counters().imports, 1);
    let later = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert!(later.found.computing.is_some());
}

#[test]
fn a_run_that_came_back_whole_is_left_to_the_look_after_the_trim() {
    // A text with its checkpoint goes to the drive and leaves RAM, as above.
    let mut f = Following::new("landed");
    let mut devices = Devices::default();
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    for i in 1..10 {
        f.text(i);
    }
    f.all_into_ram(&mut devices);
    f.machine.has(0);
    for _ in 0..3 {
        f.trimmed(&mut devices);
        f.written();
        f.pumped(&mut devices);
    }
    assert!(f.cache.in_ram.as_ref().is_some_and(|ram| ram.get(hashes[0]).is_none()));

    // Every page of the pool is far and the floor keeps none: once only the index holds
    // the run, the trim takes it first.
    f.cache.far = Some(FarPages { first: 0, page_bytes: PAGE });
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert!(probe.found.computing.is_some(), "the run is brought back");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while f.cache.busy() {
        assert!(std::time::Instant::now() < deadline, "the run did not come back");
        f.cache.pump(&mut f.pool, &mut devices);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(f.cache.ssd_counters().imports_cut, 0, "it came whole");
    // The trim after the pump in which it came leaves it to the prompt that waited for it,
    // which then finds it, nobody else holding it (#104: the trim took its far pages, the
    // prompt looked again and asked the drive for the same run, and so on for ever).
    f.trimmed(&mut devices);
    let again = f.cache.probe(&mut f.pool, None, &chain, &tokens);
    assert!(again.found.computing.is_none(), "the drive was asked again");
    assert_eq!((again.found.pages.len(), again.idle_full, again.idle_tail), (3, 3, false));
    assert_eq!(f.cache.ssd_counters().imports, 1);
    // After that look it is the prompt cache's like any page nobody holds, once another
    // conversation has been used since: the one used last is kept (#246).
    f.text(30);
    f.trimmed(&mut devices);
    assert!(!f.cache.index.holds(hashes[2]), "the next trim takes it");
}

#[test]
fn the_coldest_of_a_full_ram_is_written_ahead_and_the_rest_waits() {
    // Room for the floor and four pages more: RAM writes what is beyond
    // room for its reserve of sixteen pages.
    let mut f = Following::with("ahead", true, STATE + RESERVE * PAGE + 4 * PAGE);
    let mut devices = Devices::default();
    f.all_into_ram(&mut devices);
    f.pumped(&mut devices);
    let written = f.written();
    assert_eq!(written.pages_written, 0, "three pages and the reserve fit: {written:?}");
    // More texts: RAM fills, and writes the coldest, the first text first.
    for i in 0..8 {
        f.text(i);
        f.all_into_ram(&mut devices);
        f.pumped(&mut devices);
    }
    let written = f.written();
    assert!(written.pages_written > 0, "{written:?}");
    assert!(written.pages_written < 27, "the newest stay unwritten: {written:?}");
    // RAM holds what its budget does; what went had been written.
    let ram = f.cache.ram_counters();
    assert_eq!((ram.pages, ram.pages_dropped), (24, 0), "{ram:?}");
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(f.hashes.iter().all(|hash| ssd.has_or_queued(Kind::Page, *hash)), "coldest first");
}

#[test]
fn the_floor_the_server_plans_is_the_floor_the_cache_keeps() {
    // The server refuses a limit below the prompt cache's floor and names the floor at load:
    // the places of `floor_places` as the devices lock them (#198). Where places share a chunk,
    // these lie in a chunk of their own (review 1 of #198: place 0 lay alone and the second
    // place locked a chunk of three; #78 review: the plan named one place of a small model split
    // over two cards, about 19 MiB, while the cache kept a chunk of three places on each card).
    const MIB: u64 = 1 << 20;
    let spec = PrefixCache {
        checkpoint_bytes: vec![10 * MIB, 9 * MIB],
        tails_per_slot: None,
        chunk_bytes: 32 * MIB,
    };
    assert_eq!(spec.floor_bytes(2, false), 4 * 10 * MIB + 4 * 9 * MIB, "one for each and two");
    let ram = PinnedRam::new(1 << 30);
    let _parts: Vec<_> = (spec.checkpoint_bytes.iter())
        .map(|&bytes| ram.place_chunks(None, bytes, 64, spec.chunk_bytes as usize))
        .collect();
    let config = RuntimeConfig {
        cells_per_page: PER_PAGE,
        cache_ram: 64 * spec.bytes(),
        max_slots: 2,
        ..RuntimeConfig::default()
    };
    let cache = Cache::new("m", &spec, None, &config).with_ram(Some(ram));
    assert_eq!(cache.place_floor, spec.floor_bytes(2, false));
    // A place of more than half a chunk is locked alone, and so is every place without
    // chunks.
    let alone = PrefixCache { checkpoint_bytes: vec![17 * MIB, 0], ..spec.clone() };
    assert_eq!(alone.floor_bytes(2, false), 4 * 17 * MIB);
    let unchunked = PrefixCache { chunk_bytes: 0, ..spec };
    assert_eq!(unchunked.floor_bytes(2, false), 4 * 19 * MIB);
}

#[test]
fn the_cache_counts_its_places_as_the_books_do_one_by_one() {
    // Counting the places in use, what one more adds and how many fit is linear in the
    // places (#78 review: a search of the free places for every place, and a sort of the
    // chunks of all places in use for every candidate, were about 10 ms of the conductor per
    // new checkpoint with 1600 places). The counts agree with the books' own.
    let ram = PinnedRam::new(1 << 30);
    let _places = ram.place_chunks(None, 100, 64, 400);
    let config =
        RuntimeConfig { cells_per_page: PER_PAGE, cache_ram: 64 * 100, ..RuntimeConfig::default() };
    let spec = PrefixCache { checkpoint_bytes: vec![100], tails_per_slot: None, chunk_bytes: 400 };
    let mut cache = Cache::new("m", &spec, None, &config);
    cache.floor = 2;
    let mut cache = cache.with_ram(Some(ram.clone()));
    // Places 0 to 9 taken, then 2, 5 and 6 given back: the floor's chunk of places 0 and 1,
    // and chunks 2-5 and 6-9, each with places in use.
    for _ in 0..10 {
        cache.unused_place().unwrap();
    }
    for place in [2, 5, 6] {
        cache.free_places.push(place);
    }
    let in_use: Vec<u32> = cache.places_in_use().collect();
    assert_eq!(in_use, [0, 1, 3, 4, 7, 8, 9]);
    assert_eq!(cache.places_held(), ram.places_held(&in_use).unwrap());
    assert_eq!(cache.places_held(), 2 * 100 + 2 * 400);
    let (chunks, count) = cache.chunks_in_use();
    assert_eq!(cache.adds(chunks.as_ref(), count, 2), 0, "its chunk is held already");
    assert_eq!(cache.adds(chunks.as_ref(), count, 6), 0);
    assert_eq!(cache.adds(chunks.as_ref(), count, 10), 400, "a chunk nobody holds");
    assert_eq!(cache.least_adds(), 0);
    // The newest place given back goes first, and what is free is known at once.
    assert_eq!(cache.free_places.pop(), Some(6));
    assert!(cache.free_places.contains(5) && !cache.free_places.contains(6));
    assert_eq!(cache.free_places.remove(0), 2);
    assert_eq!(cache.free_places.iter().collect::<Vec<_>>(), [5]);
}

#[test]
fn a_run_from_the_drive_ends_at_a_page_whose_parent_left_the_index() {
    // The pages of a run come in one by one. A page whose parent the index no longer knows
    // would hang on that missing parent until it enters (#260, `PrefixIndex::adopt`). The run
    // ends at it instead: what follows hangs on nothing.
    let mut f = Following::new("parent-left");
    let mut devices = Devices::default();
    let tokens: Vec<u64> = (0..16).map(|t| 90_000 + t).collect();
    let chain = f.cache.chain(&tokens);
    let names = chain.hashes().to_vec();
    let root = f.cache.root;
    let mut held = Sequence::new();
    held.append(&mut f.pool, 4 * u64::from(PER_PAGE)).unwrap();
    let pages = held.pages().to_vec();
    let come = |f: &mut Following, id: u64, index: usize, page: PageId| {
        let parts = f.cache.ram_buffer().expect("a buffer");
        f.cache.page_in(&mut f.pool, id, index, page.0, parts, true, None);
    };

    // With its parent in the index, a page enters.
    let id = f
        .cache
        .ssd
        .as_mut()
        .unwrap()
        .test_import(vec![(names[0], root, 1), (names[1], names[0], 2)]);
    come(&mut f, id, 0, pages[0]);
    come(&mut f, id, 1, pages[1]);
    assert!(f.cache.index.page(names[0]).is_some() && f.cache.index.page(names[1]).is_some());
    assert!(!f.cache.ssd.as_ref().unwrap().test_failed(id));

    // Its parent gone from the index while the run was on its way: the run ends there, and
    // the page is not in the index.
    let id = f
        .cache
        .ssd
        .as_mut()
        .unwrap()
        .test_import(vec![(names[2], names[1], 3), (names[3], names[2], 4)]);
    come(&mut f, id, 0, pages[2]);
    assert!(f.cache.index.page(names[2]).is_some());
    held.release(&mut f.pool);
    f.cache.evict(&mut f.pool, u32::MAX);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    assert!(f.cache.index.page(names[2]).is_none(), "the page the run follows left");
    let mut again = Sequence::new();
    again.append(&mut f.pool, u64::from(PER_PAGE)).unwrap();
    come(&mut f, id, 1, again.pages()[0]);
    assert!(f.cache.index.page(names[3]).is_none(), "it entered under a name nobody knows");
    assert!(f.cache.ssd.as_ref().unwrap().test_failed(id));
    again.release(&mut f.pool);
}

#[test]
fn far_pages_behind_a_near_page_do_not_keep_the_cache_busy() {
    // Review 1 of the ssdwrites lane: the trim counted the due far pages of a text whose last
    // page is near as going, though neither the write-ahead nor the far eviction passes a near
    // page; they were never written, and the cache stayed busy and above its allowance.
    // Pages 0..6 are near, 6.. far.
    let mut f = Following::with("far-behind-near", true, STATE + RESERVE * PAGE);
    f.cache.far = Some(FarPages { first: 6, page_bytes: PAGE });
    let mut devices = Devices::default();
    // A holder takes the near pages 3, 4, 5 and is never published.
    let mut holder = Sequence::new();
    holder.append(&mut f.pool, 12).unwrap();
    // Text X gets far pages while the near ones are taken ...
    let tokens: Vec<u64> = (0..68).map(|t| 777_000 + t).collect();
    let mut chain = f.cache.chain(&tokens);
    let mut x = Sequence::new();
    x.append(&mut f.pool, 64).unwrap();
    holder.release(&mut f.pool);
    // ... and its last page is near: the near pages came free meanwhile.
    x.append(&mut f.pool, 4).unwrap();
    let pages = x.pages().to_vec();
    assert!(pages[..pages.len() - 1].iter().all(|page| page.0 >= 6) && pages.last().unwrap().0 < 6);
    f.cache.index.publish(&mut f.pool, &mut x, &mut chain, &tokens, 68, Priority::NORMAL);
    x.release(&mut f.pool);
    // Newer texts, the last kept above the tier.
    for i in 50..52 {
        f.text(i);
    }
    for _ in 0..50 {
        f.trimmed(&mut devices);
        f.pumped(&mut devices);
        f.written();
    }
    assert_eq!(f.cache.far_waiting(&f.pool).0, 0, "nothing the trim can take waits for the drive");
    assert!(!f.cache.busy(), "the cache stays busy for nothing");
    assert!(pages.iter().all(|page| f.pool.refcount(*page) == 1), "X's pages stay where they are");
}

// --- a drive that does not keep up (#482) --------------------------------

/// The checkpoints that leave the cache for the drive in this pump, by the page they hang on.
fn queued_states(f: &Following) -> Vec<ChainHash> {
    let ssd = f.cache.ssd.as_ref().unwrap();
    let states = ssd.queued.iter().filter(|(kind, _)| *kind == Kind::State);
    let mut hashes: Vec<ChainHash> = states.map(|(_, hash)| *hash).collect();
    hashes.sort_unstable_by_key(|hash| hash.to_bytes());
    hashes
}

/// The request `owner` leaves a checkpoint at the end of `hash`, and the index gives it up again
/// at once: it is due on the drive.
fn due(f: &mut Following, devices: &mut Devices, hash: ChainHash, owner: u64) {
    assert!(f.cache.save(0, hash, Owner(owner), false).taken);
    written(&mut f.cache);
    let place = f.cache.index.checkpoint(hash).unwrap().0 as u32;
    let out = f.cache.index_state_out(place, hash);
    f.cache.index.set_checkpoint(hash, None).unwrap();
    f.cache.give_up(place, out);
    f.cache.settle_leaving(&mut f.pool, devices);
}

/// [`due`] for the checkpoint after the second page of `text`, whose end the index holds for a
/// later request: the conversation resumes from there.
fn due_followed(f: &mut Following, devices: &mut Devices, text: &[ChainHash], owner: u64) {
    if f.cache.index.checkpoint(text[2]).is_none() {
        assert!(f.cache.save(0, text[2], Owner(owner + 100), false).taken);
    }
    due(f, devices, text[1], owner);
}

/// Whether the drive has the checkpoint `hash`.
fn stored(f: &Following, hash: ChainHash) -> bool {
    f.cache.ssd.as_ref().unwrap().stored(Kind::State, hash)
}

/// Ends the engine of `f`, and the checkpoints it wrote in the order they left their places.
fn stop_order(f: &mut Following, devices: &mut Devices) -> Vec<ChainHash> {
    devices.asked.clear();
    let mut names: Vec<(u32, ChainHash)> =
        f.cache.placed.iter().map(|(place, hash)| (*place, *hash)).collect();
    let ram = f.cache.in_ram.as_ref().unwrap();
    names.extend(
        ram.in_order()
            .into_iter()
            .filter_map(|hash| Some((ram.get(hash)?.checkpoint?.place, hash))),
    );
    f.cache.drain_all(&mut f.pool, devices);
    let out = of(&devices.asked, TransferKind::StateOut);
    out.iter().map(|out| names.iter().find(|(place, _)| place == out).unwrap().1).collect()
}

/// A tail of `tokens` under `prior` with a checkpoint that the request `owner` takes: its anchor,
/// or with `end` the state at its end.
fn tail_of(
    f: &mut Following,
    prior: ChainHash,
    tokens: &[u64],
    owner: u64,
    end: bool,
) -> ChainHash {
    let mut seq = Sequence::new();
    seq.append(&mut f.pool, tokens.len() as u64).unwrap();
    let page = seq.pages()[0];
    f.cache.index.insert_tail(&mut f.pool, prior, tokens, page, Priority::NORMAL);
    seq.release(&mut f.pool);
    let hash = PrefixIndex::tail_hash(prior, tokens);
    let saved = match end {
        true => f.cache.save_end(0, hash, Owner(owner)),
        false => f.cache.save(0, hash, Owner(owner), false),
    };
    assert!(saved.taken);
    written(&mut f.cache);
    hash
}

/// The pages of `tokens`, which the index holds and nobody else.
fn publish(f: &mut Following, tokens: &[u64]) -> Vec<ChainHash> {
    let mut chain = f.cache.chain(tokens);
    let mut seq = Sequence::new();
    seq.append(&mut f.pool, tokens.len() as u64).unwrap();
    let (pool, cells) = (&mut f.pool, tokens.len() as u64);
    f.cache.index.publish(pool, &mut seq, &mut chain, tokens, cells, Priority::NORMAL);
    seq.release(&mut f.pool);
    chain.hashes().to_vec()
}

#[test]
fn checkpoints_written_ahead_never_wait_for_a_drive_that_stands_still() {
    // The run of #482: RAM is full of checkpoints that only it holds, which are written ahead,
    // and the writer has every buffer. Each step waited a quarter of a second for each of them,
    // failed, and the next step waited for the same ones again: 42.6 of 205 s, 182 waits, all of
    // this kind. They stay in their places now, and nothing waits or is counted as lost.
    let mut f = Following::on_a_drive_that_stands_still("ahead-still", 10 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let mut ends = vec![f.hashes[2]];
    ends.extend((0..7).map(|i| f.text(i)[2]));
    for (owner, end) in ends.iter().enumerate() {
        assert!(f.cache.save(0, *end, Owner(owner as u64), false).taken);
        written(&mut f.cache);
    }
    f.all_into_ram(&mut devices);
    assert_eq!(f.cache.ram_counters().checkpoints, 8);
    let mut asked = 0;
    for _ in 0..50 {
        asked += of(&f.pumped(&mut devices), TransferKind::StateOut).len();
        f.trimmed(&mut devices);
    }
    assert_eq!(asked, 3, "as many as there are buffers, each copied once");
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.waited_ns, counters.states_skipped, counters.states_behind), (0, 0, 0));
    // The drive goes on: every one reaches it, as on a drive that keeps up.
    f.gate.shut(false);
    for _ in 0..8 {
        f.written();
        f.pumped(&mut devices);
    }
    assert!(f.written().states_written >= 7, "all but what RAM has room for");
    f.cache.drain_all(&mut f.pool, &mut devices);
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_written, counters.states_skipped), (8, 0), "{counters:?}");
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(ends.iter().all(|end| ssd.stored(Kind::State, *end)));
}

#[test]
fn a_drive_that_is_behind_gets_the_ends_of_conversations_and_not_what_they_left_behind() {
    let told: Arc<std::sync::Mutex<Vec<(bool, String)>>> = Arc::default();
    let sink = told.clone();
    let log = SsdLog(Arc::new(move |warn, line| sink.lock().unwrap().push((warn, line))));
    let mut f = Following::on_a_drive_that_stands_still("ends-first", 8 * STATE + RESERVE * PAGE);
    f.cache.ssd.as_mut().unwrap().log = Some(log);
    let mut devices = Devices::default();
    let texts: Vec<Vec<ChainHash>> = (0..7).map(|i| f.text(i)).collect();
    // The writer begins the first and stands still; two that later turns left behind wait.
    due(&mut f, &mut devices, texts[0][2], 1);
    f.gate.begun(1);
    due_followed(&mut f, &mut devices, &texts[1], 2);
    due_followed(&mut f, &mut devices, &texts[2], 3);
    assert_eq!(f.cache.ssd_counters().states_skipped, 0);
    assert!(told.lock().unwrap().is_empty());

    // Every buffer is with the writer. One more that was left behind is not written, and the
    // log says once that the drive is behind.
    due_followed(&mut f, &mut devices, &texts[3], 4);
    assert!(f.cache.ssd.as_mut().unwrap().behind());
    // The ends of two conversations take the buffers of the two that wait.
    due(&mut f, &mut devices, texts[4][2], 5);
    due(&mut f, &mut devices, texts[5][2], 6);
    let mut ends = [texts[0][2], texts[4][2], texts[5][2]];
    ends.sort_unstable_by_key(|hash| hash.to_bytes());
    assert_eq!(queued_states(&f), ends);
    // A third finds nothing that is worth less.
    due(&mut f, &mut devices, texts[6][2], 7);
    assert_eq!(queued_states(&f), ends);
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_skipped, counters.states_behind), (4, 4), "{counters:?}");
    assert_eq!((counters.waited_ns, counters.pending), (0, 3), "{counters:?}");
    let lines = told.lock().unwrap().clone();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].0 && lines[0].1.contains("does not keep up"), "{lines:?}");

    // What was kept is written under its name. While the drive counts as behind, one that was
    // left behind is not even copied out of its place, though a buffer is free now.
    f.gate.shut(false);
    let counters = f.written();
    assert_eq!((counters.states_written, counters.write_errors), (3, 0), "{counters:?}");
    assert!(ends.iter().all(|end| stored(&f, *end)));
    devices.asked.clear();
    due_followed(&mut f, &mut devices, &texts[3], 8);
    assert!(devices.asked.is_empty(), "{:?}", devices.asked);
    due(&mut f, &mut devices, texts[6][2], 9);
    assert_eq!(f.written().states_written, 4);
    assert!(stored(&f, texts[6][2]) && !stored(&f, texts[3][1]));
}

#[test]
fn a_drive_that_is_behind_gets_the_start_of_a_text_and_not_holes_in_it() {
    // RAM has room for the floor of pages alone, and a text of forty leaves the devices, its end
    // first, while the writer stands still.
    let mut f = Following::on_a_drive_that_stands_still("starts", 2 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let count = 40;
    let tokens: Vec<u64> = (0..count * u64::from(PER_PAGE)).map(|t| 7_000 + t).collect();
    let pages = publish(&mut f, &tokens);
    for _ in 0..count + 3 {
        f.cache.evict(&mut f.pool, 1);
        f.pumped(&mut devices);
    }
    let counters = f.cache.ssd_counters();
    assert_eq!(counters.waited_ns, 0);
    assert!(counters.pages_behind > 0, "{counters:?}");
    assert_eq!(counters.pages_behind, f.cache.ram_counters().pages_dropped);
    // What RAM and the writer hold is the start of the text, but for the record the writer had
    // begun: a prompt finds a text from its first page on.
    let ram = f.cache.in_ram.as_ref().unwrap();
    let held: Vec<usize> = (0..pages.len()).filter(|at| ram.get(pages[*at]).is_some()).collect();
    let start = held.iter().enumerate().take_while(|(i, at)| i == *at).count();
    assert!(start >= RESERVE as usize - 5, "{held:?}");
    assert!(held.len() - start <= 1, "{held:?}");
    f.gate.shut(false);
    f.cache.drain_all(&mut f.pool, &mut devices);
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(pages[..start].iter().all(|hash| ssd.stored(Kind::Page, *hash)));
}

#[test]
fn a_prompt_takes_what_waits_for_a_drive_that_stands_still_back_from_it() {
    // The writer has begun a page of another text and stands still. A prompt wants a text back
    // whose pages RAM has handed the writer: they come back unwritten, and nothing waits.
    let mut f = Following::on_a_drive_that_stands_still("back", 4 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let first = f.text(0);
    let hashes = f.hashes.clone();
    assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
    written(&mut f.cache);
    f.all_into_ram(&mut devices);
    f.cache.clean(Item::Page, first[0]);
    f.gate.begun(1);
    for hash in &hashes {
        f.cache.clean(Item::Page, *hash);
    }
    assert_eq!(f.cache.ssd_counters().pending, 4);
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
    assert_eq!((probe.brought, probe.found.pages.len()), (3, 3));
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.waited_ns, counters.pending), (0, 1), "{counters:?}");
    // They are not on the drive, and nobody believes they are: the stop writes them.
    f.gate.shut(false);
    f.cache.drain_all(&mut f.pool, &mut devices);
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(hashes.iter().all(|hash| ssd.stored(Kind::Page, *hash)));
    assert!(ssd.stored(Kind::State, hashes[2]));
}

#[test]
fn the_anchor_of_the_newest_turn_is_kept_like_its_end_until_a_later_turn_has_a_deeper_one() {
    // The next turn often parts inside the reply: then it resumes from the anchor, and the end
    // is no use to it. A drive that was behind got the end alone, and after a restart such a
    // conversation was replayed from its root (review of #482).
    for (later, in_ram) in [(false, true), (true, true), (false, false), (true, false)] {
        let tag = format!("anchor-{later}-{in_ram}");
        let mut f = Following::with(&tag, true, 8 * STATE + 64 * PAGE);
        let mut devices = Devices::default();
        let prior = f.hashes[2];
        let anchor = tail_of(&mut f, prior, &[12, 13], 1, false);
        let end = tail_of(&mut f, prior, &[12, 13, 14], 1, true);
        // The next turn keeps the reply and goes on past it.
        let next = later.then(|| {
            let tokens: Vec<u64> = (0..16).collect();
            let page = publish(&mut f, &tokens)[3];
            assert!(f.cache.save(0, page, Owner(2), false).taken);
            written(&mut f.cache);
            page
        });
        if in_ram {
            f.all_into_ram(&mut devices);
        }
        assert_eq!([anchor, end].map(|hash| f.cache.spared(hash)), [later; 2]);
        // A drive that was behind gets those a later turn replaced at the stop as well, but last.
        f.cache.ssd.as_mut().unwrap().short();
        let order = stop_order(&mut f, &mut devices);
        let expected: Vec<ChainHash> = next.into_iter().chain([anchor, end]).collect();
        assert_eq!(order, expected);
        assert!(expected.iter().all(|hash| stored(&f, *hash)));
    }
}

#[test]
fn an_end_that_the_next_turn_did_not_keep_is_spared_and_the_last_anchor_is_not() {
    let mut f = Following::with("parted", true, 8 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    let prior = f.hashes[2];
    let anchor = tail_of(&mut f, prior, &[12], 1, false);
    let end = tail_of(&mut f, prior, &[12, 13], 1, true);
    // The next turn parts inside the reply, and the page it fills begins with the anchor's text.
    let tokens: Vec<u64> = (0..13).chain([90, 91, 92, 93, 94, 95, 96]).collect();
    let next = publish(&mut f, &tokens)[4];
    let next_anchor = tail_of(&mut f, next, &[97], 2, false);
    let next_end = tail_of(&mut f, next, &[97, 98], 2, true);
    let spared =
        |f: &mut Following| [anchor, end, next_anchor, next_end].map(|hash| f.cache.spared(hash));
    assert_eq!(spared(&mut f), [true, true, false, false], "on the devices");
    while f.cache.evict(&mut f.pool, 1).pages > 0 {
        f.cache.settle_leaving(&mut f.pool, &mut devices);
    }
    assert_eq!(spared(&mut f), [true, true, false, false], "in RAM");
    f.cache.drain_all(&mut f.pool, &mut devices);
    assert_eq!(spared(&mut f), [true, true, false, false], "on the drive");
}

#[test]
fn a_prompt_asked_again_makes_the_anchor_it_resumed_from_its_own() {
    // The same prompt again: it resumes at the anchor of the first and takes none of its own.
    // Its end is a later request's, but the anchor is still the newest turn's.
    let mut f = Following::with("again", true, 8 * STATE + 64 * PAGE);
    let prior = f.hashes[2];
    let anchor = tail_of(&mut f, prior, &[12], 1, false);
    let _end = tail_of(&mut f, prior, &[12, 13], 1, true);
    let id = f.cache.index.checkpoint(anchor).unwrap();
    f.cache.restore(1, id, Owner(2));
    written(&mut f.cache);
    let _other = tail_of(&mut f, prior, &[12, 70], 2, true);
    assert!(!f.cache.spared(anchor));
    // A turn that goes on from it and has an anchor of its own leaves it behind.
    f.cache.restore(1, id, Owner(3));
    written(&mut f.cache);
    let _next = tail_of(&mut f, prior, &[12, 80], 3, false);
    let _next_end = tail_of(&mut f, prior, &[12, 80, 81], 3, true);
    assert!(f.cache.spared(anchor));
}

#[test]
fn a_page_whose_text_resumes_deeper_is_told_from_a_start_that_texts_share() {
    let mut f = Following::with("resumes", true, 8 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    // Two texts of six pages that share the first two, with checkpoints at the shared pages'
    // end, inside the first text and at both ends.
    let one: Vec<u64> = (500..524).collect();
    let two: Vec<u64> = one[..8].iter().copied().chain(600..616).collect();
    let (one, two) = (publish(&mut f, &one), publish(&mut f, &two));
    assert_eq!(one[1], two[1]);
    for (owner, hash) in [one[1], one[3], one[5], two[5]].into_iter().enumerate() {
        assert!(f.cache.save(0, hash, Owner(owner as u64), false).taken);
        written(&mut f.cache);
    }
    // The pages leave one at a time, the ends first, as a pool makes room for a prompt.
    while f.cache.evict(&mut f.pool, 1).pages > 0 {
        f.cache.settle_leaving(&mut f.pool, &mut devices);
    }
    let spared =
        |f: &mut Following| [one[1], one[3], one[5], two[5]].map(|hash| f.cache.spared(hash));
    assert_eq!(spared(&mut f), [false, true, false, false]);
    // The end of the first text is given up, and then a page before the end of the second: what
    // is left of each is the deepest there is.
    f.cache.ram_give_up(Item::Page, one[5]);
    assert_eq!(spared(&mut f), [false, false, true, false], "nothing finds a lost page's");
    f.cache.ram_give_up(Item::Page, two[3]);
    f.cache.ram_give_up(Item::Checkpoint, one[3]);
    assert!(f.cache.spared(one[1]), "it is on its way to the drive");
    f.cache.states_out.clear();
    f.cache.not_on_its_way(one[3]);
    assert!(!f.cache.spared(one[1]));
}

#[test]
fn a_new_checkpoint_takes_the_place_of_one_that_waits_for_a_slow_drive_and_was_left_behind() {
    // Every place is held by a checkpoint that only RAM holds, and the drive stands still.
    // Running conversations save the states their next turns resume from. Those in RAM that a
    // deeper one follows kept their places for the drive's sake and the new ones were not taken:
    // on the 27B a next turn replayed 7562 rows, 62 s to its first token (#482).
    let mut f = Following::on_a_drive_that_stands_still("places", 8 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    // Texts with a checkpoint inside and one at the end, until the places are full.
    let places = f.cache.policy_now().capacity();
    let mut texts = 0;
    while f.cache.index.checkpoints() < places {
        let text = f.text(texts);
        for at in [1, 2] {
            if f.cache.index.checkpoints() < places {
                let owner = Owner(10 * u64::from(texts) + at as u64);
                assert!(f.cache.save(0, text[at], owner, false).taken);
                written(&mut f.cache);
            }
        }
        texts += 1;
    }
    while f.cache.evict(&mut f.pool, 1).pages > 0 {
        f.cache.settle_leaving(&mut f.pool, &mut devices);
    }
    f.pumped(&mut devices);
    let ram = f.cache.in_ram.as_ref().unwrap();
    let waits = |hash: &ChainHash| {
        ram.get(*hash).and_then(|entry| entry.checkpoint).is_some_and(|held| !held.stored)
    };
    let waiting = ram.in_order().into_iter().filter(waits);
    let waiting: Vec<ChainHash> = waiting.collect();
    let (followed, ends): (Vec<_>, Vec<_>) =
        waiting.into_iter().partition(|hash| f.cache.spared(*hash));
    assert!(followed.len() >= 2 && !ends.is_empty(), "{followed:?} {ends:?}");
    // What the writer was given frees three places; after them one that was left behind goes for
    // each new one, and no end of another conversation does.
    for i in 0..3 + followed.len() as u32 {
        let end = f.text(100 + i)[2];
        let saved = f.cache.save(0, end, Owner(1000 + u64::from(i)), false);
        assert!(saved.taken, "the {i}th: {saved:?}");
        f.cache.settle_leaving(&mut f.pool, &mut devices);
        written(&mut f.cache);
        f.pumped(&mut devices);
    }
    let ram = f.cache.in_ram.as_ref().unwrap();
    let left = ram.in_order().into_iter().filter_map(|hash| ram.get(hash)?.checkpoint);
    assert_eq!(left.filter(|held| !held.stored).count(), ends.len());
    assert_eq!(f.cache.ssd_counters().waited_ns, 0);
}

#[test]
fn reads_that_hold_the_buffers_do_not_make_a_drive_one_that_is_behind() {
    // The buffers for checkpoints are shared with the prompts that bring some back: with three
    // of those (four agents after a restart) a checkpoint that left its place found none, the
    // idle drive was called slow, and for half a minute it did not get what it always got.
    let mut f = Following::with("reads", true, 8 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    let texts: Vec<Vec<ChainHash>> = (0..3).map(|i| f.text(i)).collect();
    let ssd = f.cache.ssd.as_mut().unwrap();
    let held: Vec<_> = (0..3).map(|_| ssd.park_buffer().unwrap()).collect();
    due(&mut f, &mut devices, texts[0][2], 1);
    // Also while the writer has a page, which gives no buffer for a checkpoint back.
    f.gate.shut(true);
    f.cache.evict(&mut f.pool, 1);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    let other = f.cache.in_ram.as_ref().unwrap().in_order()[0];
    f.cache.clean(Item::Page, other);
    f.gate.begun(1);
    due(&mut f, &mut devices, texts[1][2], 1);
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_skipped, counters.states_behind), (2, 0), "{counters:?}");
    assert_eq!(counters.waited_ns, 0, "{counters:?}");
    f.gate.shut(false);
    f.written();
    f.cache.ssd.as_mut().unwrap().free_states.extend(held);
    assert!(!f.cache.ssd.as_mut().unwrap().behind());
    // Every buffer is free: a checkpoint that a later one follows is written too.
    let text = f.text(9);
    due_followed(&mut f, &mut devices, &text, 2);
    f.written();
    assert!(stored(&f, text[1]));
}

#[test]
fn reads_that_hold_the_pages_of_ram_do_not_make_a_drive_one_that_is_behind() {
    let mut f = Following::with("page-reads", true, 2 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let text = f.text(0);
    let held: Vec<_> = std::iter::from_fn(|| f.cache.ram_buffer()).collect();
    assert!(held.len() >= RESERVE as usize);
    f.all_into_ram(&mut devices);
    assert!(!f.cache.ssd.as_mut().unwrap().behind());
    assert_eq!(f.cache.ssd_counters().pages_behind, 0);
    assert!(text.iter().all(|page| f.cache.in_ram.as_ref().unwrap().get(*page).is_none()));
}

#[test]
fn a_checkpoint_whose_buffer_a_prompt_took_is_written_when_the_drive_goes_on() {
    // RAM wrote the ends of conversations ahead when a prompt wanted a buffer: the one taken
    // back stayed marked as on the drive, and never got there.
    let mut f = Following::on_a_drive_that_stands_still("displaced", 10 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let mut ends = vec![f.hashes[2]];
    ends.extend((0..7).map(|i| f.text(i)[2]));
    for (owner, end) in ends.iter().enumerate() {
        assert!(f.cache.save(0, *end, Owner(owner as u64), false).taken);
        written(&mut f.cache);
    }
    f.all_into_ram(&mut devices);
    f.pumped(&mut devices);
    f.gate.begun(1);
    assert_eq!(queued_states(&f).len(), 3);
    f.cache.ssd.as_mut().unwrap().short();
    let parts = f.cache.displace_state(true).expect("two wait");
    f.cache.ssd.as_mut().unwrap().free_states.push(parts);
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.states_skipped, counters.states_behind), (0, 0), "it has its place");
    f.gate.shut(false);
    f.written();
    f.cache.drain_all(&mut f.pool, &mut devices);
    assert!(ends.iter().all(|end| stored(&f, *end)), "{:?}", f.cache.ssd_counters());
}

#[test]
fn a_checkpoint_a_prompt_took_back_from_the_writer_reaches_the_drive_all_the_same() {
    // The writer holds checkpoints back while a prompt waits, and the prompt takes one back
    // from it. The drive gets it whether the engine ends before it hangs in the index, its way
    // into its place fails, or it lands.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Then {
        Ends,
        Fails,
        Lands,
    }
    for then in [Then::Ends, Then::Fails, Then::Lands] {
        let mut f = Following::new(&format!("taken-back-{then:?}"));
        let mut devices = Devices::default();
        let hashes = f.hashes.clone();
        f.cache.hold_writes(true);
        due(&mut f, &mut devices, hashes[2], 1);
        let tokens: Vec<u64> = (0..13).collect();
        let chain = f.cache.chain(&tokens);
        let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
        assert!(probe.found.computing.is_some());
        assert_eq!(f.cache.ssd_counters().pending, 0, "the writer does not have it");
        if then == Then::Ends {
            f.cache.drain_all(&mut f.pool, &mut devices);
        } else {
            devices.fail_next = then == Then::Fails;
            f.pumped(&mut devices);
            let landed = f.cache.index.checkpoint(hashes[2]).is_some();
            assert_eq!(landed, then == Then::Lands);
            f.cache.hold_writes(false);
            f.written();
        }
        let counters = f.cache.ssd_counters();
        assert!(stored(&f, hashes[2]), "{then:?}: {counters:?}");
        assert_eq!((counters.states_written, counters.states_skipped), (1, 0), "{counters:?}");
    }
}

#[test]
fn what_a_text_that_lost_its_end_leaves_on_the_drive_can_be_resumed() {
    // A text of forty pages leaves the devices, its end first, while the writer stands still,
    // with checkpoints of two requests after its tenth and its last page. The end is lost, so
    // the first is the one the conversation resumes from.
    let mut f = Following::on_a_drive_that_stands_still("lost-end", 4 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let count = 40;
    let tokens: Vec<u64> = (0..count * u64::from(PER_PAGE)).map(|t| 7_000 + t).collect();
    let pages = publish(&mut f, &tokens);
    for (owner, at) in [(1, 9), (2, 39)] {
        assert!(f.cache.save(0, pages[at], Owner(owner), false).taken);
        written(&mut f.cache);
    }
    for _ in 0..count + 3 {
        f.cache.evict(&mut f.pool, 1);
        f.pumped(&mut devices);
    }
    f.gate.shut(false);
    f.cache.drain_all(&mut f.pool, &mut devices);
    let ssd = f.cache.ssd.as_ref().unwrap();
    let start = pages.iter().take_while(|hash| ssd.stored(Kind::Page, **hash)).count();
    assert!((10..40).contains(&start), "{start}");
    assert!(stored(&f, pages[9]), "{:?}", f.cache.ssd_counters());
}

#[test]
fn pages_that_wait_for_a_slow_drive_go_for_a_running_sequence_that_needs_the_memory() {
    let mut f = Following::on_a_drive_that_stands_still("way", 4 * STATE + 40 * PAGE);
    let mut devices = Devices::default();
    let mut texts: Vec<Vec<ChainHash>> = (0..8).map(|i| f.text(i)).collect();
    texts.push(f.hashes.clone());
    f.all_into_ram(&mut devices);
    for hash in texts.iter().flatten() {
        f.cache.clean(Item::Page, *hash);
    }
    f.gate.begun(1);
    let bytes = |f: &Following| f.cache.in_ram.as_ref().unwrap().bytes();
    let before = bytes(&f);
    assert_eq!((before, f.cache.ssd_counters().pending), (27 * PAGE, 27));
    // As many as are needed go, and the ends of the texts.
    assert_eq!(f.cache.give_way(&mut f.pool, &mut devices, 6 * PAGE), (0, true));
    assert_eq!(before - bytes(&f), 6 * PAGE);
    let ram = f.cache.in_ram.as_ref().unwrap();
    assert!(texts.iter().all(|text| ram.get(text[0]).is_some() && ram.get(text[1]).is_some()));
    // Never below the floor of the level.
    f.cache.give_way(&mut f.pool, &mut devices, 100 * PAGE);
    assert_eq!(bytes(&f), f.cache.page_floor);
    assert!(!f.cache.give_way(&mut f.pool, &mut devices, 100 * PAGE).1);
    let counters = f.cache.ssd_counters();
    assert_eq!((counters.waited_ns, counters.pages_behind), (0, 0), "{counters:?}");
}

#[test]
fn everything_that_waits_for_the_drive_shares_one_budget() {
    // Each checkpoint waited a quarter of a second of its own until #482. Here the loop may wait
    // 60 ms in a row, and a hundred things in turn have reason to: checkpoints that must leave
    // their places, pages that find no room in RAM, prompts whose page the writer has begun.
    let patience = Duration::from_millis(60);
    let mut f = Following::shaped("budget", true, 4 * STATE + RESERVE * PAGE, |ssd| SsdConfig {
        min_cells: PER_PAGE,
        patience,
        ..ssd
    });
    f.gate.shut(true);
    let mut devices = Devices::default();
    let begun = std::time::Instant::now();
    let hashes = f.hashes.clone();
    f.all_into_ram(&mut devices);
    f.cache.clean(Item::Page, hashes[0]);
    f.gate.begun(1);
    let tokens: Vec<u64> = (0..13).collect();
    let chain = f.cache.chain(&tokens);
    for i in 0..34 {
        f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
        let end = f.text(i)[2];
        due(&mut f, &mut devices, end, u64::from(i));
        f.all_into_ram(&mut devices);
        f.pumped(&mut devices);
    }
    let took = begun.elapsed();
    let counters = f.cache.ssd_counters();
    assert!(counters.states_behind > 20 && counters.pages_behind > 20, "{counters:?}");
    let waited = Duration::from_nanos(counters.waited_ns);
    assert!(waited >= patience, "{waited:?}");
    // The budget, one part in a hundred of the time, and what a loaded machine wakes late: a
    // wait of its own for each would be over six seconds.
    assert!(waited < patience + took / 100 + Duration::from_millis(500), "{waited:?} of {took:?}");
}

/// Two turns of a conversation about text `i`: the first ended inside the text's third page and
/// left its state there, the second goes on to the page's end. The text's pages, and the tail.
fn two_turns(f: &mut Following, i: u32) -> (Vec<ChainHash>, ChainHash) {
    let start = 1000 * (u64::from(i) + 1);
    let begins: Vec<u64> = (start..start + 8).collect();
    let prior = publish(f, &begins)[1];
    let first = tail_of(f, prior, &[start + 8, start + 9], 10 * u64::from(i) + 1, false);
    let text = f.text(i);
    assert!(f.cache.save(0, text[2], Owner(10 * u64::from(i) + 2), false).taken);
    written(&mut f.cache);
    (text, first)
}

#[test]
fn a_stop_whose_time_is_over_leaves_the_newest_conversations_whole_on_the_drive() {
    // The stop wrote every checkpoint before the first page. A drive at 70 MB/s took the two
    // minutes it had for about fifty of them, most of them replaced by a later turn, and the next
    // start found none of four conversations (#482).
    for (in_ram, behind) in [(false, false), (true, false), (false, true)] {
        let tag = format!("stop-late-{in_ram}-{behind}");
        let told: Arc<std::sync::Mutex<Vec<String>>> = Arc::default();
        let mut f = Following::shaped(&tag, true, 16 * STATE + 64 * PAGE, |ssd| SsdConfig {
            min_cells: PER_PAGE,
            patience: Duration::from_secs(20),
            ..ssd
        });
        // The log says that the time is over once what waited is dropped: the drive goes on then,
        // and would write whatever is left.
        let (sink, gate) = (told.clone(), f.gate.clone());
        f.cache.ssd.as_mut().unwrap().log = Some(SsdLog(Arc::new(move |_, line| {
            if line.contains("a stop gives it") {
                gate.shut(false);
            }
            sink.lock().unwrap().push(line);
        })));
        let mut devices = Devices::default();
        let turns: Vec<_> = (0..5).map(|i| two_turns(&mut f, i)).collect();
        if in_ram {
            f.all_into_ram(&mut devices);
        }
        if behind {
            f.cache.ssd.as_mut().unwrap().short();
        }
        // Three pages and a checkpoint for each of two conversations, and a page more. The stop
        // is over when the writer comes for the tenth record, whatever the machine's speed.
        f.gate.open_for(9);
        let stop = f.cache.ssd.as_ref().unwrap().stop_over_handle();
        f.gate.stop_over_after(9, stop);
        f.cache.drain_all(&mut f.pool, &mut devices);
        let ssd = f.cache.ssd.as_ref().unwrap();
        let whole: Vec<bool> = (turns.iter())
            .map(|(text, _)| {
                ssd.stored(Kind::State, text[2])
                    && text.iter().all(|hash| ssd.stored(Kind::Page, *hash))
            })
            .collect();
        assert_eq!(whole, [false, false, false, true, true], "{tag}");
        assert!(turns.iter().all(|(_, first)| !ssd.stored(Kind::State, *first)), "{tag}");
        assert_eq!(f.cache.ssd_counters().pending, 0, "nothing is left with the writer");
        let told = told.lock().unwrap();
        assert!(told.iter().any(|line| line.contains("2 of the 5")), "{told:?}");
    }
}

/// What the drive takes within the stop's time is stored, however long it stood still first. Eight
/// older conversations fill the buffers of RAM with unwritten pages, and the newest lies on the
/// devices alone: its pages wait for buffers of pages that are written.
#[test]
fn a_drive_that_stands_still_when_the_stop_begins_costs_no_page() {
    let mut f = Following::with("stop-still", true, 2 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    f.cache.evict(&mut f.pool, 3);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    for hash in f.hashes.clone() {
        f.cache.ram_give_up(Item::Page, hash);
    }
    let older: Vec<_> = (0..8)
        .map(|i| {
            let pages = f.ended(i, 3);
            while f.cache.evict(&mut f.pool, 1).pages > 0 {
                f.cache.settle_leaving(&mut f.pool, &mut devices);
            }
            pages
        })
        .collect();
    assert!(f.cache.held() + PAGE > f.cache.allowance(), "RAM has room for another page");
    let newest = f.ended(8, 3);
    f.gate.shut(true);
    let gate = f.gate.clone();
    let opens = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(1));
        gate.shut(false);
    });
    f.cache.drain_all(&mut f.pool, &mut Devices::default());
    opens.join().unwrap();
    let ssd = f.cache.ssd.as_ref().unwrap();
    let missing = |text: &[ChainHash]| text.iter().filter(|h| !ssd.stored(Kind::Page, **h)).count();
    assert_eq!(missing(&newest), 0, "pages of the newest conversation");
    assert_eq!(older.iter().map(|text| missing(text)).sum::<usize>(), 0, "pages of the older ones");
}

/// A checkpoint on its way to the drive lies in ordinary memory beside the books, and the plan of
/// the RAM has room for the base buffers: books that are full and a machine at its headroom cost
/// the stop no checkpoint and no page.
#[test]
fn full_books_and_a_machine_at_its_headroom_cost_the_stop_nothing() {
    for full in ["headroom", "limit"] {
        let tag = format!("stop-full-{full}");
        let mut f = Following::with(&tag, true, 16 * STATE + 64 * PAGE);
        let mut devices = Devices::default();
        let texts: Vec<_> = (0..3).map(|i| two_turns(&mut f, i).0).collect();
        f.all_into_ram(&mut devices);
        match full {
            "headroom" => f.machine.has(f.machine.machine().headroom() + STATE / 2),
            _ => f.ram.set_limit(f.ram.used()),
        }
        f.cache.drain_all(&mut f.pool, &mut devices);
        let ssd = f.cache.ssd.as_ref().unwrap();
        assert!(texts.iter().all(|text| ssd.stored(Kind::State, text[2])), "{full}");
        assert!(texts.iter().flatten().all(|hash| ssd.stored(Kind::Page, *hash)), "{full}");
    }
}

/// An extra buffer for a checkpoint leaves room for one page: the conversation on the devices
/// alone, which goes last, finds a buffer for its pages.
#[test]
fn the_stops_buffers_for_checkpoints_leave_room_for_a_page() {
    let mut f = Following::with("stop-one-page", true, 16 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    for i in 1..6 {
        let pages = f.ended(i, 3);
        f.all_into_ram(&mut devices);
        pages.iter().for_each(|hash| f.cache.clean(Item::Page, *hash));
    }
    f.written();
    f.cache.pump(&mut f.pool, &mut devices);
    // The pages that the drive has are on the devices again, and RAM holds nothing.
    for hash in f.cache.in_ram.as_ref().unwrap().in_order() {
        f.cache.ram_give_up(Item::Page, hash);
    }
    let mut texts = Vec::new();
    for i in 0..6 {
        let text = f.ended(i, 3);
        assert!(f.cache.save(0, text[2], Owner(u64::from(i)), false).taken);
        written(&mut f.cache);
        texts.push(text);
    }
    f.cache.in_ram.as_mut().unwrap().shed();
    f.ram.set_limit(f.ram.used() + STATE + PAGE / 2);
    f.gate.each_takes(Duration::from_millis(50));
    f.cache.drain_all(&mut f.pool, &mut devices);
    let ssd = f.cache.ssd.as_ref().unwrap();
    assert!(texts.iter().all(|text| ssd.stored(Kind::State, text[2])));
    assert!(texts.iter().flatten().all(|hash| ssd.stored(Kind::Page, *hash)));
}

/// Numbers that look random and are the same in every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// A cache as some requests left it, by `seed`: conversations whole or in part on the devices, in
/// RAM and on the drive, with room in RAM for all of them or for few.
fn as_requests_left_it(seed: u64, tag: &str, stop_limit: Duration) -> Following {
    let mut dice = Dice(seed);
    let pages = RESERVE + [0, 0, 4, 40][dice.below(4) as usize];
    let budget = (4 + dice.below(12)) * PAGE + pages * PAGE;
    let machine = TestMachine::new(PLENTY);
    // A checkpoint is a page long here: every record takes the drive as long as its bytes.
    // The drive is the test's alone where it can be: memory.
    let memory = std::path::Path::new("/dev/shm");
    let dir = match memory.is_dir() {
        true => memory.join(folder(tag).file_name().unwrap()),
        false => folder(tag),
    };
    let mut f = following_on(dir, machine.machine(), 1 << 30, budget, 2, PAGE, |ssd| SsdConfig {
        min_cells: PER_PAGE,
        patience: Duration::from_secs(20),
        stop_limit,
        ..ssd
    });
    f.machine = machine;
    let mut devices = Devices::default();
    for i in 0..4 + dice.below(7) as u32 {
        let text = f.ended(i, 1 + dice.below(6) as usize);
        if dice.below(4) > 0
            && f.cache.save(0, *text.last().unwrap(), Owner(u64::from(i)), false).taken
        {
            f.cache.settle_leaving(&mut f.pool, &mut devices);
            written(&mut f.cache);
        }
        if dice.below(3) > 0 {
            f.cache.evict(&mut f.pool, dice.below(8) as u32);
            f.cache.settle_leaving(&mut f.pool, &mut devices);
        }
        if dice.below(4) == 0 {
            for hash in text {
                f.cache.clean(Item::Page, hash);
            }
        }
        if dice.below(3) == 0 {
            f.pumped(&mut devices);
            f.trimmed(&mut devices);
        }
        f.written();
    }
    let little = [0, PAGE, 3 * PAGE][dice.below(3) as usize];
    match dice.below(4) {
        0 => f.ram.set_limit(f.ram.used() + little),
        1 => f.machine.has(f.machine.machine().headroom() + little),
        _ => {}
    }
    f
}

/// Whatever lies where and however fast the drive is, a stop leaves on the drive what it left there
/// when it held the devices until the end: each record, but for the last two of its plan where
/// it ran out of time.
///
/// The stop before has a tenth less time, for the unevenness of a loaded machine. `ARES_TEST_STOPS`
/// is how many caches are tried.
#[test]
fn what_a_stop_stored_before_it_still_stores() {
    const LIMIT: Duration = Duration::from_millis(1500);
    let stops = std::env::var("ARES_TEST_STOPS").ok().and_then(|n| n.parse().ok()).unwrap_or(32);
    let next = std::sync::atomic::AtomicU64::new(0);
    let one = |seed: u64| {
        let runs = [("before", LIMIT * 9 / 10), ("now", LIMIT)].map(|(which, limit)| {
            let mut f = as_requests_left_it(seed, &format!("stops-{seed}-{which}"), limit);
            let gate = f.gate.clone();
            // The time is over: what stood still goes on, and only the record under way is written.
            f.cache.ssd.as_mut().unwrap().log = Some(SsdLog(Arc::new(move |_, _| {
                gate.each_takes(Duration::ZERO);
                gate.shut(false);
            })));
            let mut dice = Dice(seed ^ 0x5eed);
            // For some forty records: time for all of them, for half, for a few, for none.
            let takes = [0, 10, 25, 60, 150][dice.below(5) as usize];
            f.gate.each_takes(Duration::from_millis(takes));
            // Some drives are as fast as another from some time on.
            let turns = [5000, 5000, 200, 500, 800][dice.below(5) as usize];
            let then = [1, 5, 15, 100][dice.below(4) as usize];
            let still = [0, 0, 0, 40, 200, 5000][dice.below(6) as usize];
            f.gate.shut(still > 0);
            let gate = f.gate.clone();
            let opens = std::thread::spawn(move || {
                let mut at = 0;
                let mut steps = [(still, None), (turns, Some(Duration::from_millis(then)))];
                steps.sort_by_key(|(when, _)| *when);
                for (when, takes) in steps.into_iter().filter(|(when, _)| *when < 1500) {
                    std::thread::sleep(Duration::from_millis(when - at));
                    at = when;
                    match takes {
                        Some(takes) => gate.each_takes(takes),
                        None => gate.shut(false),
                    }
                }
            });
            let (pool, mut devices) = (&mut f.pool, Devices::default());
            let begun = std::time::Instant::now();
            let plan = match which {
                "before" => f.cache.drain_before(pool, &mut devices),
                _ => f.cache.drain_told(pool, &mut devices),
            };
            opens.join().unwrap();
            let ssd = f.cache.ssd.as_ref().unwrap();
            let has: Vec<bool> = plan.iter().map(|(kind, hash)| ssd.stored(*kind, *hash)).collect();
            let how = format!(
                "{takes} ms each, still for {still} ms, {then} ms each after {turns} ms, {:?}",
                begun.elapsed()
            );
            (plan, has, how)
        });
        let [(plan, before, how), (same, now, _)] = &runs;
        assert_eq!(plan, same, "{seed}: the caches differ");
        // The record under way at the end of the time, and one for the unevenness of the machine.
        let mut had: Vec<usize> = (0..plan.len()).filter(|at| before[*at]).collect();
        if had.len() < plan.len() {
            had.truncate(had.len().saturating_sub(2));
        }
        if had.iter().any(|at| !now[*at]) {
            let line = |has: &[bool]| -> String {
                has.iter().map(|has| if *has { '#' } else { '.' }).collect()
            };
            return Some(format!("{seed} ({how}):\n  {}\n  {}", line(before), line(now)));
        }
        None
    };
    // What the machine held up once it does not hold up again.
    let twice = |seed: u64| one(seed).and_then(|_| one(seed));
    let worse: Vec<String> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    let seeds = std::iter::repeat_with(|| {
                        next.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    });
                    seeds.take_while(|seed| *seed < stops).filter_map(twice).collect::<Vec<_>>()
                })
            })
            .collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
    });
    assert!(worse.is_empty(), "{} of {stops} stops kept less:\n{}", worse.len(), worse.join("\n"));
}

#[test]
fn a_stop_with_time_enough_writes_the_replaced_checkpoints_last() {
    let mut f = Following::with("stop-order", true, 16 * STATE + 64 * PAGE);
    let mut devices = Devices::default();
    let turns: Vec<_> = (0..3).map(|i| two_turns(&mut f, i)).collect();
    // The newest request leaves an anchor and the state at its end.
    let prior = turns[2].0[2];
    let anchor = tail_of(&mut f, prior, &[1], 30, false);
    let end = tail_of(&mut f, prior, &[1, 2], 30, true);
    // One conversation lies in RAM alone.
    f.cache.evict(&mut f.pool, 3);
    f.cache.settle_leaving(&mut f.pool, &mut devices);
    let order = stop_order(&mut f, &mut devices);
    let at = |hash: ChainHash| order.iter().position(|is| *is == hash);
    assert_eq!(order[..4], [anchor, end, turns[1].0[2], turns[0].0[2]]);
    let replaced = [turns[2].0[2], turns[2].1, turns[1].1, turns[0].1];
    assert!(replaced.iter().all(|hash| at(*hash).is_some_and(|at| at >= 4)), "{order:?}");
    let ssd = f.cache.ssd.as_ref().unwrap();
    let pages = turns.iter().flat_map(|(text, _)| text).chain([&anchor, &end]);
    assert!(pages.into_iter().all(|hash| ssd.stored(Kind::Page, *hash)));
    assert!(order.iter().all(|hash| stored(&f, *hash)));
}

#[test]
fn a_prompt_that_takes_its_pages_back_from_the_writer_finds_the_checkpoint_that_went_before() {
    // RAM gave the conversation's checkpoint to the drive and handed the writer its pages behind
    // it. The next turn takes the pages back: they were only in RAM then and the checkpoint only
    // with the writer or on the drive, and the turn was computed from its start (#482).
    for (on_drive, tail) in [(false, false), (true, false), (false, true), (true, true)] {
        let tag = format!("before-{on_drive}-{tail}");
        let mut f = Following::with(&tag, true, 4 * STATE + RESERVE * PAGE);
        let mut devices = Devices::default();
        let other = f.text(0);
        let hashes = f.hashes.clone();
        let end = match tail {
            true => tail_of(&mut f, hashes[2], &[12, 13], 1, false),
            false => {
                assert!(f.cache.save(0, hashes[2], Owner(1), false).taken);
                written(&mut f.cache);
                hashes[2]
            }
        };
        f.all_into_ram(&mut devices);
        // The writer begins a page of another text and stands still.
        if !on_drive {
            f.gate.shut(true);
            f.cache.clean(Item::Page, other[0]);
            f.gate.begun(1);
        }
        f.cache.ram_give_up(Item::Checkpoint, end);
        f.cache.settle_leaving(&mut f.pool, &mut devices);
        if on_drive {
            f.written();
            assert!(stored(&f, end));
            let begun = f.gate.came.load(std::sync::atomic::Ordering::SeqCst);
            f.gate.shut(true);
            f.cache.clean(Item::Page, other[0]);
            f.gate.begun(begun + 1);
        }
        for hash in hashes.iter().chain(tail.then_some(&end)) {
            f.cache.clean(Item::Page, *hash);
        }
        let tokens: Vec<u64> = (0..16).collect();
        let chain = f.cache.chain(&tokens);
        let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
        assert_eq!(probe.brought, 3 + u32::from(tail), "{tag}");
        assert_eq!(probe.found.computing.map(|(hash, _)| hash), Some(end), "{tag}");
        assert_eq!(f.cache.ssd_counters().waited_ns, 0, "{tag}");
        f.gate.shut(false);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while f.cache.busy() {
            assert!(std::time::Instant::now() < deadline, "the checkpoint did not come back");
            f.pumped(&mut devices);
            std::thread::sleep(Duration::from_millis(1));
        }
        let probe = f.cache.probe(&mut f.pool, Some(&mut devices), &chain, &tokens);
        assert_eq!(probe.resume.cached_cells, if tail { 14 } else { 12 }, "{tag}");
        assert!(probe.resume.restore.is_some(), "{tag}");
    }
}

#[test]
fn a_page_of_the_devices_takes_a_buffer_at_the_stop_and_no_checkpoint_goes_before_its_turn() {
    // RAM is full of pages the drive has, with checkpoints it lacks. The pages of the newest
    // conversation need their buffers: each buffer cost a checkpoint of 157 MB, written before
    // the conversation, and two minutes at 70 MB/s were over before the first was whole.
    let mut f = Following::with("stop-buffers", true, 12 * STATE + RESERVE * PAGE);
    let mut devices = Devices::default();
    let old: Vec<_> = (0..4).map(|i| two_turns(&mut f, i)).collect();
    f.all_into_ram(&mut devices);
    let ram = f.cache.in_ram.as_ref().unwrap();
    for hash in ram.in_order() {
        f.cache.clean(Item::Page, hash);
    }
    f.written();
    let new: Vec<_> = (4..6).map(|i| two_turns(&mut f, i)).collect();
    let order = stop_order(&mut f, &mut devices);
    let ends = new.iter().rev().chain(old.iter().rev()).map(|(text, _)| text[2]);
    assert_eq!(order[..6], ends.collect::<Vec<_>>());
    assert_eq!(order.len(), 12);
    let ssd = f.cache.ssd.as_ref().unwrap();
    let pages = old.iter().chain(&new).flat_map(|(text, first)| text.iter().chain([first]));
    assert!(pages.into_iter().all(|hash| ssd.stored(Kind::Page, *hash)));
    assert!(order.iter().all(|hash| stored(&f, *hash)));
    assert_eq!(f.cache.ram_counters().pages_dropped, 0);
}
