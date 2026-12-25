//! What the suites that run the engine in this process on GPUs share: the
//! models they run on, built here once (the synthetic served small qwen35
//! model on the test device and the 27B over both cards), the routes of the
//! server over an engine, and the real model the suites of the routes
//! (`real_tools`, `real_structured`, `real_messages`, `real_responses`,
//! `real_systemone`, `real_webui`, `real_sampling`) run on when
//! `ARES_TEST_API_MODEL` names one: Qwen3.8-Flash-Next, Qwen4-35B-A3B (the
//! first part of the split file), or the 27B.
//!
//! That model is loaded the way `ares --model <file>` loads it
//! (`ares_server::load`), on the devices the server would take, under the id
//! `q` that the requests of the suites name, with the flags of
//! `ARES_TEST_API_FLAGS` as `ares` reads them (default: `--ram 8G`). The usage
//! profile of the experts stays with the tests' build (`--cache` under its
//! temporary directory) unless the flags name another directory.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_API_MODEL=Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
//!     ARES_TEST_API_FLAGS="--ram 8G --drafters mtp-q2_0.gguf" \
//!     cargo test --release -p ares-server --test real_tools -- --test-threads=1 --nocapture
//! ```
//!
//! A model loaded as the server loads it is not `repeatable`: it runs the fast
//! products, whose rounding of a row depends on the size of the step that
//! computes it, and the prompt cache changes those steps, so two replies to
//! the same request may part at a near tie. Flash-Next's are not bit for bit
//! the same from run to run besides (the CPU computes some of the experts a
//! step misses, and which ones depends on what the tiers hold; the owner
//! accepts that, `docs/dev/architecture/overview.md`, "Scope"). Where a suite
//! compares two replies to the same request, it compares them when they are
//! the same tokens and checks each on its own otherwise.
//!
//! The synthetic small model and the 27B that the suites build here
//! (`small_model`, `large_model`) run the exact products instead, which the
//! server never does: a test's tool, so that a reply from the cache is the
//! reply computed afresh up to a rounding far below a near tie, and the suites
//! compare replies token for token and probabilities number for number. They
//! are built through `ares_model`, not through the server's options.
//!
//! A suite that includes this module includes `common` as well.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ares_api::Engine;
use ares_api::Json;
use ares_cuda::{Device, Precision, Wait};
use ares_gguf::Gguf;
use ares_model::qwen35::device::{Options, Qwen35, Spread};
use ares_runtime::{GpuConfig, Model, Runtime, RuntimeConfig};
use ares_server::Config;
use ares_server::load::{self, Loaded};
use ares_server::options::{self, Kind, ModelOptions};
use ares_testing::temp::ModelFile;
use ares_tokenizer::ChatOptions;
use ares_tokenizer::Tokenizer;
use axum::Router;

use crate::common::{body_text, model_file, post, router_of, small_model_file, test_device};

/// The synthetic served small `qwen35` model (`common::small_model_file`).
pub fn small() -> Option<ModelFile> {
    small_model_file()
}

/// Whether [`Served::any`] serves the synthetic small model
/// (`ARES_TEST_API_MODEL` is not named). A suite that also builds a model of
/// its own asks what it serves instead ([`Served::synthetic`]).
pub fn synthetic() -> bool {
    api_path().is_none()
}

/// The 27B in Q4_K_S with its MTP block (`ARES_TEST_QWEN38_27B`), which needs
/// both cards: `None` (the test skips) on a machine with one.
pub fn large() -> Option<PathBuf> {
    let path = model_file("ARES_TEST_QWEN38_27B", "the 27B Q4_K_S file (two GPUs)")?;
    if ares_cuda::devices().map_or(0, |devices| devices.len()) < 2 {
        eprintln!("skipped: the 27B Q4_K_S file needs two devices");
        return None;
    }
    Some(path)
}

/// The synthetic small model on the test device as the suites run it: exact
/// products (see the module), 4096 tokens for 4 sequences, under the id `q`.
/// `thinking` sets the template's `enable_thinking`; `None` leaves it to the
/// template.
pub fn small_model(path: &Path, thinking: Option<bool>) -> (Arc<Runtime>, Arc<Qwen35>) {
    let options = Options {
        precision: Precision::Exact,
        max_rows: 128,
        logit_rows: 16,
        window_rows: 8,
        pipeline_rows: 32,
        ..Options::default()
    };
    let gguf = Gguf::open(path).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let model = Qwen35::new(gguf, tokenizer, "q", &Spread::Single, options, 4096).unwrap();
    let config =
        RuntimeConfig { pages: 96, cells_per_page: 128, max_slots: 4, ..RuntimeConfig::default() };
    let devices = vec![Device::open(test_device(), Wait::Block).unwrap()];
    start(model, thinking, config, devices)
}

/// The 27B over both cards with its MTP block and the n-gram drafter, with
/// exact products (see the module) and a context of 1024 tokens, under the id
/// `q`. `thinking` as for
/// [`small_model`].
pub fn large_model(path: &Path, thinking: Option<bool>) -> (Arc<Runtime>, Arc<Qwen35>) {
    let options = Options {
        precision: Precision::Exact,
        max_rows: 128,
        logit_rows: 16,
        window_rows: 4,
        ..Options::default()
    };
    let spread = Spread::Tensor(vec![0.625, 0.375]);
    let gguf = Gguf::open(path).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let model = Qwen35::new(gguf, tokenizer, "q", &spread, options, 1024).unwrap();
    let config = RuntimeConfig {
        pages: 24,
        cells_per_page: 128,
        max_slots: 4,
        window_rows: 4,
        ..RuntimeConfig::default()
    };
    let devices =
        vec![Device::open(0, Wait::Block).unwrap(), Device::open(1, Wait::Block).unwrap()];
    start(model, thinking, config, devices)
}

fn start(
    model: Qwen35,
    thinking: Option<bool>,
    config: RuntimeConfig,
    devices: Vec<Device>,
) -> (Arc<Runtime>, Arc<Qwen35>) {
    let model = Arc::new(match thinking {
        Some(on) => model.with_chat_options(ChatOptions {
            variables: vec![("enable_thinking".to_owned(), Json::Bool(on))],
            ..ChatOptions::default()
        }),
        None => model,
    });
    let as_model: Arc<dyn Model> = model.clone();
    let gpu = GpuConfig::new(&config, &*as_model);
    let runtime = Arc::new(Runtime::start_gpu(as_model, devices, config, gpu).unwrap());
    (runtime, model)
}

/// The routes of the server over `engine`, as `ares --model` serves it.
pub async fn router(engine: Arc<dyn Engine>) -> Router {
    router_of(engine, ModelOptions::default(), Config::default()).await
}

/// A request with a JSON body to `path` of `app`: its status and its body.
pub async fn ask(app: &Router, path: &str, body: &serde_json::Value) -> (u16, String) {
    let response = post(app, path, &body.to_string()).await;
    let status = response.status().as_u16();
    (status, body_text(response).await)
}

/// The server a suite of the routes runs on, and what it serves.
pub struct Served {
    pub app: Router,
    pub engine: Arc<dyn Engine>,
    /// The runtime, when it was built here (not for a model loaded as the
    /// server loads it).
    pub runtime: Option<Arc<Runtime>>,
    pub path: PathBuf,
    /// Whether a request gives the same tokens every time: for a model built
    /// here, not for one loaded as the server loads it (see the module).
    pub repeatable: bool,
    /// The model loaded as the server loads it, which this keeps loaded.
    _loaded: Option<ApiModel>,
    /// The synthetic file of `small()`, kept until the server stops.
    file: Option<ModelFile>,
}

impl Served {
    /// The model of `ARES_TEST_API_MODEL` if one is named, else the synthetic
    /// small qwen35 model; `None` (and a note) when neither is. `thinking` as
    /// for [`small_model`].
    pub async fn any(thinking: Option<bool>) -> Option<Self> {
        if let Some(path) = api_path() {
            let model = ApiModel::load(&path, thinking);
            let engine = model.engine();
            return Some(Self {
                app: router(engine.clone()).await,
                engine,
                runtime: None,
                path,
                repeatable: false,
                _loaded: Some(model),
                file: None,
            });
        }
        let file = small()?;
        let (runtime, _) = small_model(&file, thinking);
        let path = file.path().to_owned();
        let mut served = Self::over(runtime, path).await;
        served.file = Some(file);
        Some(served)
    }

    /// The server over `runtime`, which was built here from `path`.
    pub async fn over(runtime: Arc<Runtime>, path: PathBuf) -> Self {
        let served = Self::over_engine(runtime.clone(), path).await;
        Self { runtime: Some(runtime), ..served }
    }

    /// The server over any `engine`, which serves the model file `path`.
    pub async fn over_engine(engine: Arc<dyn Engine>, path: PathBuf) -> Self {
        let app = router(engine.clone()).await;
        Self { app, engine, runtime: None, path, repeatable: true, _loaded: None, file: None }
    }

    /// Whether this serves the synthetic small model. What a request carries
    /// for that model alone (a bias on the number a token has in its
    /// vocabulary) depends on this and not on the environment: a test that
    /// builds the 27B itself runs beside tests on the synthetic model.
    pub fn synthetic(&self) -> bool {
        self.file.is_some()
    }

    /// A request with a JSON body: its status and its body.
    pub async fn ask(&self, path: &str, body: &serde_json::Value) -> (u16, String) {
        ask(&self.app, path, body).await
    }
}

/// The real model file the suites run on in place of the synthetic small
/// model, if one is named (and the tests that open GPUs are enabled).
pub fn api_path() -> Option<PathBuf> {
    std::env::var_os("ARES_TEST_CUDA")?;
    std::env::var_os("ARES_TEST_API_MODEL").map(PathBuf::from)
}

/// A model loaded as the server loads it, unloaded as the server unloads it
/// when it is dropped: the next test's load finds the devices as this one
/// found them (a dropped engine gives its memory back later, on its threads,
/// and a load of a mixture on two cards that came before that was refused for
/// want of room).
pub struct ApiModel {
    loaded: Option<Loaded>,
    pub path: PathBuf,
}

impl Drop for ApiModel {
    fn drop(&mut self) {
        if let Some(loaded) = self.loaded.take() {
            loaded.unload();
        }
    }
}

impl ApiModel {
    /// Loads the file. `thinking` sets whether the model thinks when a
    /// request does not say (`--chat-var enable_thinking=...`); `None` leaves
    /// it to the model.
    pub fn load(path: &Path, thinking: Option<bool>) -> Self {
        let architecture =
            Gguf::open(path).expect("the model file opens").architecture().map(str::to_owned);
        let flags = std::env::var("ARES_TEST_API_FLAGS").unwrap_or_else(|_| "--ram 8G".to_owned());
        let mut model = ModelOptions::default();
        model.load.model = path.to_owned();
        model.load.name = Some("q".to_owned());
        let mut words = flags.split_whitespace();
        while let Some(word) = words.next() {
            let (flag, kind) = options::lookup(word).unwrap_or_else(|| panic!("a flag: {word}"));
            let value = match kind {
                Kind::Value => words.next().unwrap_or_else(|| panic!("{flag} takes a value")),
                Kind::Switch(true) => "true",
                Kind::Switch(false) => "false",
            };
            options::set(&mut model, flag, value).unwrap_or_else(|e| panic!("{e}"));
        }
        if let Some(on) = thinking {
            model.load.chat_variables.retain(|(name, _)| name != "enable_thinking");
            model.load.chat_variables.push(("enable_thinking".to_owned(), Json::Bool(on)));
        }
        if model.load.cache.is_none() {
            let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned());
            let name = format!("api-model-{}", stem.unwrap_or_default());
            let profile = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
            model.load.cache = Some(profile);
        }
        let loaded = load::load(&model.load).expect("the model loads");
        eprintln!(
            "RES loaded {} ({}) with {flags:?}",
            path.display(),
            architecture.as_deref().unwrap_or("?")
        );
        Self { loaded: Some(loaded), path: path.to_owned() }
    }

    pub fn engine(&self) -> Arc<dyn Engine> {
        self.loaded.as_ref().expect("the model is loaded until it is dropped").engine()
    }
}

/// Whether two replies to the same request must be the same: always for a
/// repeatable model, and for one that is not when they are the same tokens
/// (the token hashes the chat route reports). Says so when they are not.
pub fn must_agree(repeatable: bool, hash: &str, other: &str, what: &str) -> bool {
    if repeatable || hash == other {
        return true;
    }
    println!("RES {what}: other tokens ({hash} and {other}), each reply checked on its own");
    false
}
