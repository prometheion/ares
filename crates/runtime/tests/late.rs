//! The late writer ([`LateWriters`]): who waits for it and how long, and what a process killed in the
//! middle leaves.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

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

/// `LateWriters::finish` waits for the late writer, and the store opens after it has ended.
#[test]
fn finish_waits_for_the_late_writer_and_the_store_opens_after_it() {
    let _serial = serial();
    let dir = TempDir::new("finish");
    let gate = WriterGate::open_for(usize::MAX);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&dir.0) };
    let e = engine(&model(1), config(at));
    let prompt = Rng(1).prompt(200);
    let a = e.ask(&prompt, 20);
    gate.shut();
    e.rt.shutdown();
    drop(e);

    let (done, waited) = mpsc::channel();
    let waiting = std::thread::spawn(move || {
        LateWriters::finish();
        let _ = done.send(());
    });
    assert!(
        waited.recv_timeout(Duration::from_millis(150)).is_err(),
        "finish returned while the gate held the writer"
    );
    gate.open();
    waited.recv_timeout(Duration::from_secs(60)).expect("finish ended");
    waiting.join().unwrap();

    let e = engine(&model(1), config(store(&dir.0)));
    let s = e.snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
    assert!(s.counters.ssd.store_pages > 0, "{s}");
    let next = format!("{prompt}{}{}", a.run.text, Rng(2).prompt(40));
    let b = e.ask(&next, 20);
    assert!(b.report.cached_tokens >= 200, "{:?}", b.report);
    assert_eq!(b.report.replayed_rows, 0, "{:?}", b.report);
}

/// A model that is loaded again waits for its own late writer until that has everything, however
/// long it takes; another model's is cut after ten seconds. One that hangs in the drive is waited
/// for once: the next load goes on at once, and its store stays closed.
#[test]
fn a_load_waits_for_its_own_late_writer_and_cuts_the_others() {
    let _serial = serial();
    let ends = |model_name: &str| {
        let dir = TempDir::new(model_name);
        let gate = WriterGate::open_for(usize::MAX);
        let at = SsdConfig {
            before_write: Some(gate.gate()),
            model: model_name.to_owned(),
            ..store(&dir.0)
        };
        let e = engine(&model(1), config(at));
        let prompt = Rng(7).prompt(200);
        let text = e.ask(&prompt, 20).run.text;
        gate.shut();
        e.rt.shutdown();
        (dir, gate, format!("{prompt}{text}{}", Rng(8).prompt(40)))
    };
    let (own, own_gate, next) = ends("own");
    let (other, _hangs, _) = ends("other");
    let opens = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(11));
        own_gate.open();
    });
    LateWriters::before_load("own");
    opens.join().unwrap();
    assert!(!LateWriters::writes("own") && LateWriters::writes("other"));
    let report = engine(&model(1), config(store(&own.0))).ask(&next, 20).report;
    assert!(report.cached_tokens >= 200 && report.replayed_rows == 0, "{report:?}");

    let begun = Instant::now();
    for _ in 0..3 {
        LateWriters::before_load("own");
        LateWriters::before_load("other");
    }
    assert!(!LateWriters::finish());
    let e = engine(&model(1), config(store(&other.0)));
    assert!(begun.elapsed() < Duration::from_secs(5), "{:?}", begun.elapsed());
    let s = e.snapshot();
    assert!(!s.counters.ssd.enabled && s.ssd_problem.is_some());
}

/// A cut drops what the writer has not begun, and the store opens.
#[test]
fn a_cut_ends_the_late_writer_and_its_store_opens() {
    let _serial = serial();
    let dir = TempDir::new("cut");
    let slow = SsdGate(Arc::new(|| std::thread::sleep(Duration::from_millis(100))));
    let at = SsdConfig { before_write: Some(slow), ..store(&dir.0) };
    let e = engine(&model(1), config(at));
    let _ = e.ask(&Rng(3).prompt(300), 20);
    e.rt.shutdown();
    drop(e);
    LateWriters::cut();
    assert!(LateWriters::finish(), "the cut did not end the late writer");
    let e = engine(&model(1), config(store(&dir.0)));
    let s = e.snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
    assert!(s.counters.ssd.store_pages < 18, "everything was written: {s}");
}

/// A late writer that panics counts as ended: nobody waits for it, and its store opens.
#[test]
fn a_late_writer_that_panics_is_not_waited_for() {
    let _serial = serial();
    let dir = TempDir::new("panic");
    let gate = WriterGate::open_for(usize::MAX);
    let at = SsdConfig {
        before_write: Some(gate.gate()),
        log: Some(SsdLog(Arc::new(|_, line| panic!("{line}")))),
        ..store(&dir.0)
    };
    let e = engine(&model(1), config(at));
    let _ = e.ask(&Rng(9).prompt(200), 20);
    gate.shut();
    e.rt.shutdown();
    drop(e);
    LateWriters::cut();
    std::thread::sleep(Duration::from_millis(300));
    gate.open();
    assert!(LateWriters::finish(), "the late writer that panicked is still waited for");
    let s = engine(&model(1), config(store(&dir.0))).snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
}

/// A process killed with SIGKILL in the middle of a late writer's records leaves a store that
/// opens.
#[test]
fn a_kill_9_in_the_middle_leaves_a_store_that_opens() {
    const CHILD: &str = "ARES_TEST_LATE_KILL";
    let _serial = serial();
    if let Some(dir) = std::env::var_os(CHILD) {
        let dir = PathBuf::from(dir);
        let slow = SsdGate(Arc::new(|| std::thread::sleep(Duration::from_millis(20))));
        let at = SsdConfig { before_write: Some(slow), ..store(&dir) };
        let e = engine(&model(1), config(at));
        let _ = e.ask(&Rng(5).prompt(200), 20);
        e.rt.shutdown();
        drop(e);
        std::thread::sleep(Duration::from_secs(30));
        return;
    }
    let dir = TempDir::new("kill");
    let exe = std::env::current_exe().unwrap();
    let mut child = std::process::Command::new(exe)
        .args(["--exact", "a_kill_9_in_the_middle_leaves_a_store_that_opens", "--nocapture"])
        .env(CHILD, &dir.0)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let has_segment = || -> bool {
        let Ok(entries) = std::fs::read_dir(&dir.0) else { return false };
        for entry in entries.flatten() {
            let Ok(inner) = std::fs::read_dir(entry.path()) else { continue };
            if inner.flatten().any(|file| {
                file.path().extension().is_some_and(|ext| ext == "pages" || ext == "states")
            }) {
                return true;
            }
        }
        false
    };
    let deadline = Instant::now() + Duration::from_secs(60);
    while !has_segment() {
        assert!(Instant::now() < deadline, "the child wrote no segment");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(25));
    child.kill().unwrap();
    let _ = child.wait();
    let e = engine(&model(1), config(store(&dir.0)));
    let s = e.snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
    let _ = e.ask(&Rng(6).prompt(100), 10);
}
