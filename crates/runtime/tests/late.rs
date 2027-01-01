//! The late writer at the process's end: `finish` waits, `cut` ends it, and a process killed
//! in the middle leaves a store that opens.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use ares_runtime::testing::HostExecutor;
use ares_runtime::{
    LateWriters, RequestReport, Runtime, RuntimeConfig, Snapshot, Split, SsdConfig, SsdGate,
    SyntheticConfig, SyntheticModel,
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
        .with_pool(config.pages, config.cells_per_page);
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

/// A reload cuts a late writer whose drive never opens after the limit, opens its store, and has
/// the newest conversation whole.
#[test]
fn a_reload_cuts_a_late_writer_that_never_opens_and_opens_the_store() {
    let _serial = serial();
    let dir = TempDir::new("reload-cut");
    // Enough records for the newest of three conversations (about 23) and not all three (about 69).
    let gate = WriterGate::open_for(40);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&dir.0) };
    let e = engine(&model(1), config(at));
    let mut texts: Vec<String> = (0..3).map(|i| Rng(320 + i).prompt(200)).collect();
    let mut answers = Vec::new();
    for text in &texts {
        answers.push(e.ask(text, 20).run.text);
    }
    for (text, answer) in texts.iter_mut().zip(&answers) {
        *text += answer;
        *text += &Rng(330).prompt(40);
    }
    e.rt.shutdown();
    drop(e);
    let newest = texts[2].clone();
    let (done, result) = mpsc::channel();
    let loading = std::thread::spawn(move || {
        let e = engine(&model(1), config(store(&dir.0)));
        let s = e.snapshot();
        let answer = e.ask(&newest, 20);
        let _ = done.send((s.counters.ssd.enabled, s.ssd_problem, answer.report));
    });
    let (enabled, problem, report) =
        result.recv_timeout(Duration::from_secs(60)).expect("the reload after the cut");
    loading.join().unwrap();
    assert!(enabled, "{problem:?}");
    assert!(report.cached_tokens >= 200, "{report:?}");
    assert_eq!(report.replayed_rows, 0, "{report:?}");
}

/// Another load waits for the late writers of the process before it starts its engine.
#[test]
fn another_load_waits_for_the_late_writer_before_it_allocates() {
    let _serial = serial();
    let first_dir = TempDir::new("another-first");
    let second_dir = TempDir::new("another-second");
    let first_model = model(1);
    let gate = WriterGate::open_for(0);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&first_dir.0) };
    let e = engine(&first_model, config(at));
    let first = Rng(341).prompt(200);
    let _ = e.ask(&first, 20);
    e.rt.shutdown();
    drop(e);

    let (done, started) = mpsc::channel();
    let second = store(&second_dir.0);
    let other = model(2);
    let loading = std::thread::spawn(move || {
        let e = engine(&other, config(second));
        let _ = done.send(());
        drop(e);
    });
    assert!(
        started.recv_timeout(Duration::from_millis(150)).is_err(),
        "another engine allocated before the late writer let go"
    );
    gate.open();
    started.recv_timeout(Duration::from_secs(60)).expect("the second engine started");
    loading.join().unwrap();
}

/// `LateWriters::cut` ends a late writer whose gate never opens and lets its store go.
#[test]
fn cut_ends_the_late_writer_and_syncs_the_store() {
    let _serial = serial();
    let dir = TempDir::new("cut");
    let gate = WriterGate::open_for(usize::MAX);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&dir.0) };
    let e = engine(&model(1), config(at));
    let prompt = Rng(3).prompt(200);
    let _ = e.ask(&prompt, 20);
    gate.shut();
    e.rt.shutdown();
    drop(e);
    LateWriters::cut();
    assert!(!LateWriters::busy(), "cut returned before the late writer ended");
    let e = engine(&model(1), config(store(&dir.0)));
    let s = e.snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
    let _ = e.ask(&Rng(4).prompt(100), 10);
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
