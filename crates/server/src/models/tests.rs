//! Tests of the models' state machine that need its internals.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ares_api::{
    DecisionRequest, DecisionSink, Engine, EngineError, EventSink, GenerateRequest, ModelCard,
    RequestId,
};

use super::*;
use crate::preset::Presets;

struct Dummy;

impl Engine for Dummy {
    fn models(&self) -> Vec<ModelCard> {
        Vec::new()
    }

    fn submit(&self, _: GenerateRequest, _: EventSink) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("no requests in this test".into()))
    }

    fn decide(&self, _: DecisionRequest, _: DecisionSink) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("no decisions in this test".into()))
    }

    fn cancel(&self, _: RequestId) {}
}

struct DummyUnit(Arc<Dummy>);

impl Unit for DummyUnit {
    fn engine(&self) -> Arc<dyn Engine> {
        self.0.clone()
    }

    fn ram(&self) -> u64 {
        0
    }

    fn unload(self: Box<Self>) {}
}

struct DummyLoader;

impl Loader for DummyLoader {
    fn load(&self, _: &Preset, _: &Site) -> Result<Box<dyn Unit>, LoadFailure> {
        Ok(Box::new(DummyUnit(Arc::new(Dummy))))
    }
}

/// While one model's file is being read, another model's request goes through:
/// the read is on the blocking pool and the models' lock is not held.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn another_models_request_runs_while_a_file_is_read() {
    let dir = std::env::temp_dir().join(format!(
        "ares-model-file-read-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("t")
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let a_path = dir.join("a.gguf");
    let b_path = dir.join("b.gguf");
    let text = format!("[a]\nmodel = {}\n[b]\nmodel = {}\n", a_path.display(), b_path.display());
    let presets = Presets::parse(&text, std::path::Path::new("models.ini"), &[], &|_| true)
        .expect("the presets are valid");
    let models =
        Arc::new(Models::start(presets, Arc::new(DummyLoader), Arc::new(SystemClock::default())));
    // b is loaded before the test starts, so a request for it only takes the
    // models' lock; it does not wait for the manager's load queue.
    drop(models.acquire("b").await.expect("b loads"));

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = std::sync::Mutex::new(release_rx);
    let watched: PathBuf = a_path.clone();
    crate::load::test_hook::set(Some(Arc::new(move |path: &std::path::Path| {
        if path == watched {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
        }
    })));
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            crate::load::test_hook::set(None);
        }
    }
    let _clear = Clear;

    let loading = tokio::spawn({
        let models = models.clone();
        async move { models.acquire("a").await.map(|_| ()) }
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("the read of a began"))
        .await
        .unwrap();
    // a's file read is held now. b's request must not wait for it.
    let b = tokio::time::timeout(Duration::from_secs(10), models.loaded("b"))
        .await
        .expect("another model's request waited for the file read")
        .expect("b is loaded");
    drop(b);
    release_tx.send(()).unwrap();
    let _ = loading.await.expect("the request to a ends");
    crate::load::test_hook::set(None);
    tokio::time::timeout(Duration::from_secs(10), models.shutdown()).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
