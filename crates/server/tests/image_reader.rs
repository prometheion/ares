//! An image is decoded in a process of its own (`images.rs`): a damaged file
//! that a decoder panics on, which ends the process of a release build, is
//! refused with a 400, and the server goes on serving.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::json;

const CHAT: &str = "/v1/chat/completions";

/// A PNG of 2 x 2 pixels with a broken palette, on which `png` 0.18.1 panics
/// ("range end index 3 out of range") instead of refusing it.
const PANICS: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACAgMAAAAP2OW3AAAABFBMVEUAAAD/maFB9wAAAAxJREFUeJxjEGDYAAAA5ADBJ6joVwAAAABJRU6AMktmKw==";

/// A chat request with the image `base64`.
fn chat(base64: &str) -> String {
    json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{base64}")}}]}]})
    .to_string()
}

#[tokio::test]
async fn an_image_a_decoder_panics_on_is_refused_and_the_server_serves_on() {
    let engine = instant();
    let app = app(&engine).await;
    for _ in 0..2 {
        let (status, error) = json(post(&app, CHAT, &chat(PANICS)).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        let message = error["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("the image cannot be read (the reader failed on it)"),
            "{message}"
        );
    }
    assert!(engine.submitted().is_empty(), "no request with a refused image reached the engine");
    let plain = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    let (status, body) = json(post(&app, CHAT, &plain.to_string()).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}
