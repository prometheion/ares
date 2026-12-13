//! A request whose sequence a check finds wrong in a step (#291): its client gets an error,
//! the requests beside it their whole answers, and the engine goes on. Through the real
//! runtime with the synthetic model on a host executor that finds the sequence wrong whose
//! prompt holds the byte 1 ([`HostExecutor::faulting_on`]).

mod common;

use std::sync::Arc;
use std::time::Duration;

use ares_api::Engine;
use ares_runtime::testing::HostExecutor;
use ares_runtime::{Runtime, RuntimeConfig, Split, SyntheticConfig, SyntheticModel};
use ares_server::options::ModelOptions;
use axum::Router;
use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

/// The byte that marks the doomed prompt: a token no other prompt holds.
const POISON: char = '\u{1}';

/// The synthetic model behind the server, its executor finding the sequence of a prompt that
/// holds [`POISON`] wrong in its `after`-th step after its first.
fn synthetic(after: u32) -> Arc<Runtime> {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 2048;
    let model = Arc::new(SyntheticModel::new(config).unwrap());
    let config = RuntimeConfig {
        pages: 4096,
        cells_per_page: 16,
        max_slots: 8,
        window_rows: 1,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
        .with_row_cost(Duration::from_millis(2), Duration::from_micros(5))
        .faulting_on(u32::from(POISON), after);
    Arc::new(Runtime::start(model, Box::new(host), config).unwrap())
}

async fn served(runtime: &Arc<Runtime>) -> Router {
    let engine: Arc<dyn Engine> = runtime.clone();
    router_of(engine, ModelOptions::default(), ares_server::Config::default()).await
}

fn completion(prompt: &str, stream: bool) -> String {
    json!({"prompt": prompt, "max_tokens": 24, "temperature": 0, "stream": stream}).to_string()
}

async fn complete(app: &Router, prompt: &str) -> (StatusCode, Value) {
    json(post(app, "/v1/completions", &completion(prompt, false)).await).await
}

const GOOD: [&str; 3] = ["the first prompt", "a second one, longer than the first", "third"];

/// The texts of the good prompts asked one at a time.
async fn alone(app: &Router) -> Vec<String> {
    let mut texts = Vec::new();
    for prompt in GOOD {
        let (status, body) = complete(app, prompt).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        texts.push(body["choices"][0]["text"].as_str().unwrap().to_string());
    }
    texts
}

/// The good prompts asked beside `doomed`, all at once: the good ones' statuses and texts.
async fn beside(app: &Router, doomed: impl std::future::Future<Output = ()>) -> Vec<String> {
    let good = async {
        let [a, b, c] = GOOD.map(|prompt| complete(app, prompt));
        let (a, b, c) = tokio::join!(a, b, c);
        let mut texts = Vec::new();
        for (status, body) in [a, b, c] {
            assert_eq!(status, StatusCode::OK, "a request beside the doomed one: {body}");
            texts.push(body["choices"][0]["text"].as_str().unwrap().to_string());
        }
        texts
    };
    let (texts, ()) = tokio::join!(good, doomed);
    texts
}

/// The engine is whole after the doomed request: it answers the next one as before, and
/// counted one request ended by a fault of its sequence.
async fn still_serves(runtime: &Runtime, app: &Router, want: &str) {
    let (status, body) = complete(app, GOOD[0]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["text"], want);
    assert_eq!(runtime.failure(), None);
    let counters = runtime.snapshot().expect("the runtime is running").counters;
    assert_eq!(counters.requests_faulted, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_whose_sequence_is_found_wrong_is_an_error_and_the_others_answer() {
    let runtime = synthetic(0);
    let app = served(&runtime).await;
    let want = alone(&app).await;
    let doomed = async {
        let (status, body) = complete(&app, &format!("this one is {POISON} wrong")).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
        assert_eq!(body["error"]["code"], "internal_error", "{body}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("the engine goes on"), "{message}");
    };
    assert_eq!(beside(&app, doomed).await, want);
    still_serves(&runtime, &app, &want[0]).await;
    runtime.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_whose_sequence_is_found_wrong_in_its_reply_ends_with_an_error() {
    let runtime = synthetic(6);
    let app = served(&runtime).await;
    let want = alone(&app).await;
    let doomed = async {
        let prompt = format!("this one is {POISON} wrong");
        let response = post(&app, "/v1/completions", &completion(&prompt, true)).await;
        assert_eq!(response.status(), StatusCode::OK, "the status was sent before the fault");
        let body = body_text(response).await;
        let stream = parse_sse(&body);
        assert!(!stream.done, "[DONE] would make the cut-off answer look whole: {body}");
        let last = stream.chunks.last().expect("chunks");
        assert_eq!(last["error"]["code"], "internal_error", "{body}");
        let message = last["error"]["message"].as_str().unwrap();
        assert!(message.contains("hold token 1"), "{message}");
        assert!(stream.chunks.len() > 2, "some text came before the fault: {body}");
    };
    assert_eq!(beside(&app, doomed).await, want);
    still_serves(&runtime, &app, &want[0]).await;
    runtime.shutdown();
}
