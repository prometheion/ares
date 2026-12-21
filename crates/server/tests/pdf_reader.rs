//! A PDF is read in a process of its own (`documents.rs`): a reader that dies
//! on a file, as the release build's parser ends its process on a panic
//! (`panic = "abort"`), refuses that request with a 400, and the server goes
//! on serving. The reader of this test's process dies on every PDF; the other
//! suites read theirs with the `ares` binary.

mod common;

use std::os::unix::fs::PermissionsExt;

use axum::http::StatusCode;
use common::*;
use serde_json::json;

const CHAT: &str = "/v1/chat/completions";

/// A chat request with a file part of `data`.
fn chat_with_file(data: &str) -> String {
    json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Summarize:"},
        {"type": "file", "file": {"filename": "report.pdf", "file_data": data}}]}]})
    .to_string()
}

#[tokio::test]
async fn a_reader_that_dies_on_a_pdf_refuses_it_and_the_server_serves_on() {
    // The reader reads the PDF and aborts, as an `ares` built for release does on a panic
    // of the parser, and leaves no core dump. Named before the routes name the `ares` binary,
    // it is the one they use.
    let reader = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dying-pdf-reader");
    let script =
        "#!/bin/sh\nulimit -c 0\ncat >/dev/null\necho 'the parser panicked' >&2\nkill -ABRT $$\n";
    std::fs::write(&reader, script).unwrap();
    std::fs::set_permissions(&reader, std::fs::Permissions::from_mode(0o755)).unwrap();
    ares_server::read_pdfs_with(reader);
    let engine = instant();
    let app = app(&engine).await;

    // "%PDF-1.4" in base64, with a page that the reader never gets to.
    let pdf = "data:application/pdf;base64,JVBERi0xLjQKJSBhIHBhZ2U=";
    for _ in 0..2 {
        let (status, error) = json(post(&app, CHAT, &chat_with_file(pdf)).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        let message = error["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains("the PDF cannot be read (the reader failed on it)"), "{message}");
        assert_eq!(error["error"]["param"], "messages[0].content[1].file", "{error}");
    }
    assert!(engine.submitted().is_empty(), "no request with a refused PDF reached the engine");

    // The server serves on: a text document and a plain message.
    let text = "data:text/plain;base64,YWxwaGEK";
    let (status, body) = json(post(&app, CHAT, &chat_with_file(text)).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let plain = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    let (status, body) = json(post(&app, CHAT, &plain.to_string()).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(engine.submitted().len(), 2);
}
