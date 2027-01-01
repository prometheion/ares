//! A server load waits for the prompt cache's late writers before it opens the model or plans.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use ares_api::{Engine, Event, EventSink, GenerateRequest, Prompt, RequestId, Sampling};
use ares_runtime::testing::HostExecutor;
use ares_runtime::{
    Machine, PinnedRam, Rule, Runtime, RuntimeConfig, Split, SsdConfig, SsdGate, SyntheticConfig,
    SyntheticModel,
};
use ares_server::load;
use ares_server::plan::LoadOptions;

const PAGE: u32 = 16;
const CHECKPOINT: u64 = 4096;
const PAGE_BYTES: u64 = 4096;
const FLOOR: u64 = 16 * PAGE_BYTES;
const RAM_LIMIT: u64 = 1 << 20;
/// What the machine has available while no late buffer is held, and while one is.
const HIGH: u64 = 1 << 30;
const LOW: u64 = 1 << 26;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join(format!("ares-server-late-load-{tag}-{}-{n}", std::process::id()));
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

fn model() -> Arc<SyntheticModel> {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 2048;
    config.prefix_cache = Some(CHECKPOINT);
    config.durable = Some(1);
    Arc::new(SyntheticModel::new(config).unwrap())
}

fn ask(rt: &Runtime, prompt: &str) -> String {
    let (done, wait) = mpsc::channel();
    let sink = EventSink::new(move |event| {
        if matches!(event, Event::Done { .. } | Event::Error(_)) {
            let _ = done.send(());
        }
        true
    });
    let request = GenerateRequest {
        lora: None,
        model: "synthetic".to_owned(),
        prompt: Prompt::Text(prompt.to_owned()),
        sampling: Sampling::default(),
        max_tokens: Some(20),
        stop: Vec::new(),
        draft: true,
        cache: true,
        structure: None,
        priority: 0,
        id: RequestId(1),
    };
    rt.submit(request, sink).expect("the request is accepted");
    wait.recv_timeout(Duration::from_secs(60)).expect("the request ended");
    "done".to_owned()
}

/// The server's load waits for the late writer before it opens the model, so that planning reads
/// an `available` the released buffers raised.
#[test]
fn the_server_load_waits_for_late_buffers_before_it_plans_with_a_rising_available() {
    let dir = TempDir::new("rising");
    let held = Arc::new(Mutex::new(None::<PinnedRam>));
    let used_by = held.clone();
    let rule = Rule {
        period: Duration::ZERO,
        reserve: 0,
        speed: 0,
        latency: Duration::ZERO,
        piece: 1,
        ..Rule::default()
    };
    let started = Instant::now();
    // The machine has little available while the old engine's late buffers are held, and all of
    // it ones the late writer lets them go.
    let machine = Machine::new(
        rule,
        move || {
            let used = used_by
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(0, PinnedRam::used);
            Some(if used == 0 { HIGH } else { LOW })
        },
        move || started.elapsed(),
    );
    let ram = PinnedRam::following(RAM_LIMIT, &machine);
    *held.lock().unwrap_or_else(|e| e.into_inner()) = Some(ram.clone());

    let armed = Arc::new(AtomicBool::new(false));
    let slow = armed.clone();
    let before_write = SsdGate(Arc::new(move || {
        if slow.swap(false, Ordering::SeqCst) {
            std::thread::sleep(Duration::from_secs(5));
        }
    }));
    let at = SsdConfig {
        min_cells: 48,
        segment_bytes: 64 << 10,
        patience: Duration::from_secs(600),
        stop_limit: Duration::from_secs(30),
        before_write: Some(before_write),
        ..SsdConfig::new(&dir.0, 1 << 30)
    };
    let runtime_config = RuntimeConfig {
        pages: 256,
        cells_per_page: PAGE,
        max_slots: 8,
        window_rows: 1,
        warm_up: false,
        cache_ram: 8 * CHECKPOINT + FLOOR,
        checkpoint_prompt_interval: 2 * PAGE,
        checkpoint_generation_interval: 2 * PAGE,
        ssd: Some(at),
        ..RuntimeConfig::default()
    };
    let model = model();
    let host = HostExecutor::new(model.clone(), model.config().max_rows, runtime_config.max_slots)
        .with_pool(runtime_config.pages, runtime_config.cells_per_page)
        .with_ram(ram.clone());
    let rt = Runtime::start(model, Box::new(host), runtime_config).expect("the engine starts");
    let _ = ask(&rt, &"a".repeat(200));
    armed.store(true, Ordering::SeqCst);
    rt.shutdown();
    drop(rt);
    assert!(ram.used() > 0, "the late writer holds no buffer of the old engine");

    assert!(load::follow(machine.clone()), "the server's machine was already set");
    let missing = dir.0.join("missing.gguf");
    let loader = std::thread::spawn(move || load::load(&LoadOptions::new(missing)));
    let result = loader.join().expect("the load thread");
    let error = result.expect_err("the missing file cannot be opened");
    assert!(error.to_string().contains("cannot open the model"), "{error}");
    let look = machine.look().expect("the machine says what it has");
    assert_eq!(look.available, HIGH, "the server load went on before the late buffers were let go");
}
