//! PDFs whose reader takes its time (`documents.rs` stops it after a minute) hold up their own
//! requests and other PDFs, and not the rest: bodies are read off the workers of the async
//! runtime, those with PDFs in turns of their own (`routes::read_apart`). The reader of these tests
//! answers after two seconds, and their runtimes have one thread, which a request that waited on
//! it would keep from every other request.

mod common;

use std::os::unix::fs::PermissionsExt;
use std::sync::Once;
use std::time::{Duration, Instant};

use axum::Router;
use axum::http::{HeaderValue, StatusCode};
use common::*;
use serde_json::{Value, json};
use tower::ServiceExt;

const PDF: &str = "JVBERi0xLjQKJSBhIHBhZ2U=";

/// The routes over `engine`, which read PDFs with a reader that takes two seconds.
async fn slow_app(engine: &std::sync::Arc<MockEngine>) -> Router {
    static READER: Once = Once::new();
    READER.call_once(|| {
        let reader = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("slow-pdf-reader");
        let script = "#!/bin/sh\ncat >/dev/null\nsleep 2\nprintf 'ok 4 0\\ntext'\n";
        std::fs::write(&reader, script).unwrap();
        std::fs::set_permissions(&reader, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Named before the routes name the `ares` binary, it is the reader they use.
        ares_server::read_files_with(reader);
    });
    app(engine).await
}

/// A chat with the PDF.
fn chat() -> Value {
    let data = format!("data:application/pdf;base64,{PDF}");
    json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "file", "file": {"filename": "report.pdf", "file_data": data}}]}]})
}

#[tokio::test]
async fn a_pdf_that_reads_slowly_keeps_no_other_request_waiting() {
    let engine = instant();
    engine.set_tokenize(4);
    let app = slow_app(&engine).await;
    let messages = json!({"model": "mock", "max_tokens": 8, "messages": [
        {"role": "user", "content": [{"type": "document", "source": {
            "type": "base64", "media_type": "application/pdf", "data": PDF}}]}]});
    let responses = json!({"model": "mock", "input": [{"role": "user", "content": [
        {"type": "input_file", "filename": "report.pdf",
         "file_data": format!("data:application/pdf;base64,{PDF}")}]}]});
    for (path, body) in [
        ("/v1/chat/completions", &chat()),
        ("/v1/messages", &messages),
        ("/v1/responses", &responses),
        ("/tokenize", &chat()),
    ] {
        let begun = Instant::now();
        let slow = async {
            let (status, answer) = json(post(&app, path, &body.to_string()).await).await;
            assert_eq!(status, StatusCode::OK, "{path}: {answer}");
            begun.elapsed()
        };
        let other = async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert_eq!(get(&app, "/health").await.status(), StatusCode::OK);
            begun.elapsed()
        };
        let (slow, other) = tokio::join!(slow, other);
        assert!(slow >= Duration::from_secs(2), "{path}: the reader was not waited for: {slow:?}");
        assert!(other < Duration::from_secs(2), "{path}: /health waited {other:?} for the PDF");
    }
    assert_eq!(engine.submitted().len(), 3, "/tokenize generates nothing");
}

/// More slow PDFs than are read at once, and more than all bodies have turns: a chat of text is
/// answered all the same.
#[tokio::test]
async fn many_slow_pdfs_keep_no_chat_of_text_waiting() {
    let engine = instant();
    let app = slow_app(&engine).await;
    let many = 4 * std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let begun = Instant::now();
    let pdfs: Vec<_> = (0..many)
        .map(|_| {
            let app = app.clone();
            tokio::spawn(
                async move { post(&app, "/v1/chat/completions", &chat().to_string()).await },
            )
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let text = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    let (status, answer) = json(post(&app, "/v1/chat/completions", &text.to_string()).await).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(engine.submitted().len(), 1, "the chat of text came before every PDF");
    assert!(begun.elapsed() < Duration::from_secs(2), "it waited {:?}", begun.elapsed());
    // The clients leave: the PDFs that wait for a turn are not read.
    pdfs.iter().for_each(tokio::task::JoinHandle::abort);
}

/// The page of a chat that names its conversation is reloaded while its PDF is read: the chat
/// goes on without it.
#[tokio::test]
async fn a_kept_chat_goes_on_when_its_page_goes_away_while_its_pdf_is_read() {
    let engine = instant();
    let app = slow_app(&engine).await;
    let mut body = chat();
    body["stream"] = json!(true);
    let mut request = post_request("/v1/chat/completions", &body.to_string());
    request.headers_mut().insert("x-conversation-id", HeaderValue::from_static("page"));
    let gone = tokio::time::timeout(Duration::from_millis(500), app.clone().oneshot(request));
    assert!(gone.await.is_err(), "the page left before the PDF was read");
    assert!(engine.submitted().is_empty());
    let begun = Instant::now();
    while engine.submitted().is_empty() {
        assert!(begun.elapsed() < Duration::from_secs(30), "the chat ended with its page");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}
