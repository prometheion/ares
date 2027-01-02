//! The late writer ([`LateWriters`]): who waits for it and how long.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

use ares_runtime::testing::{HostExecutor, TestMachine};
use ares_runtime::{
    LateWriters, PinnedRam, RequestReport, Runtime, RuntimeConfig, Snapshot, Split, SsdConfig,
    SsdGate, SsdLog, SyntheticConfig, SyntheticModel,
};
use common::*;

/// Serializes the tests of this binary: the registry and its wait are per process.
static LATE_TESTS: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    LATE_TESTS.lock().unwrap_or_else(|e| e.into_inner())
}

const PAGE: u32 = 16;
const CHECKPOINT: u64 = 4096;
const PAGE_BYTES: u64 = 4096;
const FLOOR: u64 = 16 * PAGE_BYTES;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let name = format!("ares-runtime-late-{tag}-{}-{n}", std::process::id());
        let dir = std::env::temp_dir().join(name);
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

fn model(weights: u64) -> Arc<SyntheticModel> {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 2048;
    config.prefix_cache = Some(CHECKPOINT);
    config.durable = Some(weights);
    Arc::new(SyntheticModel::new(config).unwrap())
}

fn store(dir: &Path) -> SsdConfig {
    SsdConfig {
        min_cells: 48,
        segment_bytes: 64 << 10,
        patience: Duration::from_secs(600),
        ..SsdConfig::new(dir, 1 << 30)
    }
}

fn config(ssd: SsdConfig) -> RuntimeConfig {
    RuntimeConfig {
        pages: 256,
        cells_per_page: PAGE,
        max_slots: 8,
        window_rows: 1,
        warm_up: false,
        cache_ram: 8 * CHECKPOINT + FLOOR,
        checkpoint_prompt_interval: 2 * PAGE,
        checkpoint_generation_interval: 2 * PAGE,
        ssd: Some(ssd),
        ..RuntimeConfig::default()
    }
}

struct Rig {
    rt: Runtime,
}

fn engine(model: &Arc<SyntheticModel>, config: RuntimeConfig) -> Rig {
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
        .with_pool(config.pages, config.cells_per_page)
        .with_ram(PinnedRam::following(1 << 20, TestMachine::new(64 << 30).machine()));
    Rig { rt: Runtime::start(model.clone(), Box::new(host), config).unwrap() }
}

struct Answer {
    run: Run,
    report: RequestReport,
}

impl Rig {
    fn ask(&self, prompt: &str, max_tokens: u32) -> Answer {
        let request = request(prompt, Some(max_tokens));
        let id = request.id;
        let run = run_one(&self.rt, request);
        let report = *snapshot(&self.rt).request(id).expect("the request ended");
        Answer { run, report }
    }

    fn snapshot(&self) -> Snapshot {
        snapshot(&self.rt)
    }
}

/// A gate of the writer that can be opened by the test, or shut.
struct WriterGate(Arc<(Mutex<usize>, Condvar)>);

impl WriterGate {
    fn open_for(records: usize) -> Self {
        Self(Arc::new((Mutex::new(records), Condvar::new())))
    }

    fn gate(&self) -> SsdGate {
        let gate = self.0.clone();
        SsdGate(Arc::new(move || {
            let (left, changed) = &*gate;
            let mut left = left.lock().unwrap();
            while *left == 0 {
                left = changed.wait(left).unwrap();
            }
            *left = left.saturating_sub(1);
        }))
    }

    fn open(&self) {
        let (left, changed) = &*self.0;
        *left.lock().unwrap() = usize::MAX;
        changed.notify_all();
    }

    fn shut(&self) {
        let (left, changed) = &*self.0;
        *left.lock().unwrap() = 0;
        changed.notify_all();
    }
}

impl Drop for WriterGate {
    fn drop(&mut self) {
        self.open();
    }
}

/// Whoever waits for the late writers waits until all of them have ended, unless it is told to
/// stop, which cuts none; their stores open after that and have everything.
#[test]
fn finish_waits_for_every_late_writer_and_their_stores_have_everything() {
    let _serial = serial();
    let stops = || {
        let dir = TempDir::new("finish");
        let gate = WriterGate::open_for(usize::MAX);
        let at = SsdConfig { before_write: Some(gate.gate()), ..store(&dir.0) };
        let e = engine(&model(1), config(at));
        let prompt = Rng(1).prompt(200);
        let text = e.ask(&prompt, 20).run.text;
        gate.shut();
        e.rt.shutdown();
        (dir, gate, format!("{prompt}{text}{}", Rng(2).prompt(40)))
    };
    let (one, two) = (stops(), stops());
    let stop = Arc::new(AtomicBool::new(false));
    let waits = |stop: Arc<AtomicBool>| {
        let (done, waited) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(LateWriters::finish(|| stop.load(Ordering::SeqCst)));
        });
        waited
    };
    let (all, load) = (waits(Arc::default()), waits(stop.clone()));
    one.1.open();
    let early = all.recv_timeout(Duration::from_millis(300));
    assert!(early.is_err(), "the second writer was not waited for");
    assert!(load.try_recv().is_err());
    stop.store(true, Ordering::SeqCst);
    assert!(!load.recv_timeout(Duration::from_secs(20)).expect("the load goes on"));
    assert!(LateWriters::busy(), "the writer was cut");
    two.1.open();
    assert!(all.recv_timeout(Duration::from_secs(60)).expect("they end"));
    assert!(!LateWriters::busy());
    for (dir, _, next) in [one, two] {
        let report = engine(&model(1), config(store(&dir.0))).ask(&next, 20).report;
        assert!(report.cached_tokens >= 200 && report.replayed_rows == 0, "{report:?}");
    }
}

/// Two engines that stop one after the other have the drive for as long as both their limits
/// together, as when the first had everything written before the second began to stop.
#[test]
fn late_writers_that_share_the_drive_have_the_time_of_all_of_them() {
    let _serial = serial();
    const LIMIT: Duration = Duration::from_secs(3);
    let (records, drive) = (Arc::new(AtomicU32::new(0)), Arc::new(Mutex::new(Duration::ZERO)));
    let short = Arc::new(AtomicBool::new(false));
    let dirs = [TempDir::new("drive-a"), TempDir::new("drive-b")];
    let engines = dirs.each_ref().map(|dir| {
        let (records, drive, short) = (records.clone(), drive.clone(), short.clone());
        let one_at_a_time = SsdGate(Arc::new(move || {
            records.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(*drive.lock().unwrap());
        }));
        let at = SsdConfig {
            before_write: Some(one_at_a_time),
            stop_limit: LIMIT,
            log: Some(SsdLog(Arc::new(move |_, _| short.store(true, Ordering::SeqCst)))),
            ..store(&dir.0)
        };
        let e = engine(&model(1), config(at));
        let _ = e.ask(&Rng(3).prompt(200), 20);
        e
    });
    // Each alone takes about two thirds of its time.
    *drive.lock().unwrap() = Duration::from_millis(100);
    records.store(0, Ordering::SeqCst);
    engines.iter().for_each(|e| e.rt.shutdown());
    assert!(LateWriters::finish(|| false));
    let took = records.load(Ordering::SeqCst) * 100;
    assert!(u128::from(took) > LIMIT.as_millis(), "one limit was enough: {took} ms");
    assert!(!short.load(Ordering::SeqCst), "a stop ran out of time");
}

/// A stop that holds its devices, for want of host memory, shares the drive with a late writer from
/// its beginning: the late writer has the time of both from then on, not only once the second stop
/// leaves its rest to a writer as well.
#[test]
fn a_late_writer_has_more_time_as_soon_as_another_stop_begins() {
    let _serial = serial();
    const LIMIT: Duration = Duration::from_secs(3);
    let pace = Arc::new(Mutex::new(Duration::ZERO));
    let start = |tag: &str, prompts: u64, cache_ram: u64| {
        let (dir, short, pace) =
            (TempDir::new(tag), Arc::new(AtomicBool::new(false)), pace.clone());
        // One drive for both: a record at a time.
        let drive = SsdGate(Arc::new(move || {
            let pace = pace.lock().unwrap();
            std::thread::sleep(*pace);
        }));
        let cut = short.clone();
        let at = SsdConfig {
            before_write: Some(drive),
            stop_limit: LIMIT,
            log: Some(SsdLog(Arc::new(move |_, _| cut.store(true, Ordering::SeqCst)))),
            ..store(&dir.0)
        };
        let e = engine(&model(1), RuntimeConfig { cache_ram, ..config(at) });
        for seed in 0..prompts {
            let _ = e.ask(&Rng(20 + seed).prompt(200), 20);
        }
        (e, short, dir)
    };
    let (first, cut, _a) = start("first", 1, 8 * CHECKPOINT + FLOOR);
    let (second, _, _b) = start("second", 12, CHECKPOINT);
    // The first alone takes about two thirds of its time.
    *pace.lock().unwrap() = Duration::from_millis(100);
    first.rt.shutdown();
    let began = std::time::Instant::now();
    second.rt.shutdown();
    let held = began.elapsed();
    assert!(held > LIMIT, "the second stop did not hold its devices: {held:?}");
    assert!(LateWriters::finish(|| false));
    assert!(
        !cut.load(Ordering::SeqCst),
        "the first was cut while the second stop shared its drive"
    );
}

/// A late writer that panics counts as ended: nobody waits for it, and its store opens.
#[test]
fn a_late_writer_that_panics_is_not_waited_for() {
    let _serial = serial();
    let dir = TempDir::new("panic");
    let gate = WriterGate::open_for(usize::MAX);
    let at = SsdConfig {
        before_write: Some(gate.gate()),
        stop_limit: Duration::from_millis(300),
        log: Some(SsdLog(Arc::new(|_, line| panic!("{line}")))),
        ..store(&dir.0)
    };
    let e = engine(&model(1), config(at));
    let _ = e.ask(&Rng(9).prompt(200), 20);
    gate.shut();
    e.rt.shutdown();
    drop(e);
    std::thread::sleep(Duration::from_millis(600));
    gate.open();
    assert!(LateWriters::finish(|| false), "the late writer that panicked is still waited for");
    let s = engine(&model(1), config(store(&dir.0))).snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
}
