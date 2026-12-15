//! A request whose client goes away is told as finished in the log (`ended = cancelled`), whole or
//! streamed, so that a program that reads the JSON log never sees a request that began and did not
//! end (#310).

mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};

use common::*;
use futures_util::StreamExt;
use serde_json::json;

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn lines(&self) -> Vec<String> {
        String::from_utf8_lossy(&self.0.lock().unwrap()).lines().map(str::to_owned).collect()
    }
}

fn finished_lines(captured: &Captured) -> Vec<String> {
    captured.lines().into_iter().filter(|l| l.contains("request_finished")).collect()
}

#[tokio::test]
async fn a_client_that_goes_away_leaves_a_request_finished_event_that_says_cancelled() {
    let captured = Captured::default();
    let writer = captured.clone();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // The router runs on this thread (a test's runtime has one), so its lines come here.
    let _log = tracing::subscriber::set_default(subscriber);
    let body = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});

    // Waiting for a whole reply.
    let engine = MockEngine::script(vec![Step::UntilCancelled]);
    let app = app(&engine).await;
    let call = tokio::spawn({
        let app = app.clone();
        let body = body.to_string();
        async move { post(&app, "/v1/chat/completions", &body).await }
    });
    eventually("the request to reach the engine", || engine.submitted().len() == 1).await;
    assert!(finished_lines(&captured).is_empty(), "nothing has ended while the client waits");
    call.abort();
    eventually("the cancelled request told", || finished_lines(&captured).len() == 1).await;
    let line = &finished_lines(&captured)[0];
    assert!(line.contains(r#""ended":"cancelled""#), "{line}");
    assert!(line.contains(&engine.submitted()[0].id.to_string()), "{line}");

    // Reading a stream.
    let engine = MockEngine::script(vec![text("a"), Step::UntilCancelled]);
    let app = common::app(&engine).await;
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let response = post(&app, "/v1/chat/completions", &streamed.to_string()).await;
    let mut stream = response.into_body().into_data_stream();
    let _ = stream.next().await.unwrap().unwrap();
    drop(stream);
    eventually("the second cancelled request told", || finished_lines(&captured).len() == 2).await;
    let line = &finished_lines(&captured)[1];
    assert!(line.contains(r#""ended":"cancelled""#), "{line}");
}
