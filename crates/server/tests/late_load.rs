//! A load and the end of the server wait for what the prompt caches of the models before still
//! write.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use ares_api::{Engine, Event, EventSink, GenerateRequest, Prompt, RequestId, Sampling};
use ares_runtime::testing::HostExecutor;
use ares_runtime::{
    LateWriters, Machine, PinnedRam, Rule, Runtime, RuntimeConfig, Split, SsdConfig, SsdGate,
    SyntheticConfig, SyntheticModel,
};
use ares_server::load::{self, DeviceLoader};
use ares_server::models::{Models, SystemClock};
use ares_server::options::ModelOptions;
use ares_server::plan::LoadOptions;
use ares_server::preset::Presets;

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

/// A load waits for the late writer before it plans, so that the planning reads what the machine
/// has without its buffers. Once the server stops, the load ends at once and the end of the server
/// waits; neither cuts the writer.
#[test]
fn a_load_and_the_end_of_the_server_wait_for_the_late_writer() {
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

    let shut = Arc::new(AtomicBool::new(false));
    let stands = shut.clone();
    let before_write = SsdGate(Arc::new(move || {
        while stands.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }));
    let at = SsdConfig {
        min_cells: 48,
        segment_bytes: 64 << 10,
        patience: Duration::from_secs(600),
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
    shut.store(true, Ordering::SeqCst);
    rt.shutdown();
    drop(rt);
    assert!(ram.used() > 0, "the late writer holds no buffer of the old engine");

    assert!(load::follow(machine.clone()), "the server's machine was already set");
    let missing = LoadOptions::new(dir.0.join("missing.gguf"));
    let waits = |work: Box<dyn FnOnce() -> String + Send>| {
        let (done, ended) = mpsc::channel();
        std::thread::spawn(move || done.send(work()));
        ended
    };
    let (options, seen) = (missing.clone(), machine.clone());
    let load = waits(Box::new(move || {
        let error = load::load(&options).expect_err("the file is missing");
        let look = seen.look().expect("the machine says what it has");
        assert_eq!(look.available, HIGH, "the load went on before the late buffers were let go");
        error.to_string()
    }));
    let presets = Presets::single(ModelOptions { load: missing, ..ModelOptions::default() });
    let server = waits(Box::new(move || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let id = presets.models[0].id.clone();
            let clock = Arc::new(SystemClock::default());
            let models = Arc::new(Models::start(presets, Arc::new(DeviceLoader::default()), clock));
            let asked = models.clone();
            let loading = tokio::spawn(async move { asked.wait_loaded(&id).await });
            tokio::time::sleep(Duration::from_millis(200)).await;
            models.stop_loads();
            let ended = tokio::time::timeout(Duration::from_secs(20), loading).await;
            let ended = format!("{:?}", ended.expect("the load ends at the stop").unwrap());
            assert!(LateWriters::busy(), "the stop cut the writer");
            models.shutdown().await;
            assert!(!LateWriters::busy(), "the server did not wait");
            ended
        })
    }));
    std::thread::sleep(Duration::from_secs(1));
    assert!(load.try_recv().is_err() && server.try_recv().is_err(), "they did not wait");
    shut.store(false, Ordering::SeqCst);
    let ended = server.recv_timeout(Duration::from_secs(60)).expect("the server ends");
    assert!(ended.contains("stopped before the model was loaded"), "{ended}");
    let error = load.recv_timeout(Duration::from_secs(60)).expect("the load ends");
    assert!(error.contains("cannot open the model"), "{error}");
}
