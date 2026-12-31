//! The server on a real socket: framing, disconnects and shutdown as hyper
//! and the kernel deliver them, which the in-process tests cannot show.
//! Everything binds 127.0.0.1:0.

mod common;

use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_api::{
    DecisionOutcome, DecisionRequest, DecisionResult, EngineError, FinishReason, Usage,
};
use ares_server::options::ModelOptions;
use ares_server::{Config, serve_models};
use common::socket::{Reply, find, request_bytes};
use common::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, oneshot};
use tokio::task::JoinHandle;

struct Server {
    addr: SocketAddr,
    shutdown: oneshot::Sender<()>,
    task: JoinHandle<io::Result<()>>,
}

async fn start(engine: &Arc<MockEngine>, config: Config) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown, signal) = oneshot::channel();
    let models = models_of(engine.clone(), ModelOptions::default()).await;
    let stop = async {
        let _ = signal.await;
    };
    let task = tokio::spawn(serve_models(listener, models, config, stop, std::future::pending()));
    Server { addr, shutdown, task }
}

impl Server {
    /// Signals shutdown and waits for `serve_models` to return.
    async fn stop(self) -> io::Result<()> {
        self.shutdown.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), self.task)
            .await
            .expect("serve returned in time")
            .unwrap()
    }
}

/// One request on a fresh connection, read until the server closes it.
async fn call(addr: SocketAddr, method: &str, path: &str, body: &str) -> Reply {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(&request_bytes(method, path, body)).await.unwrap();
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut raw))
        .await
        .expect("the server closed the connection")
        .unwrap();
    Reply::parse(&raw)
}

/// Reads from `stream` until `needle` has arrived. Returns everything read.
async fn read_until(stream: &mut TcpStream, needle: &str) -> Vec<u8> {
    let mut seen = Vec::new();
    let mut buf = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(10);
    while find(&seen, needle.as_bytes()).is_none() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {needle:?}, got {:?}",
            String::from_utf8_lossy(&seen)
        );
        let n = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut buf))
            .await
            .expect("the server sent more")
            .unwrap();
        assert!(n > 0, "the server closed the connection before sending {needle:?}");
        seen.extend_from_slice(&buf[..n]);
    }
    seen
}

#[tokio::test]
async fn serves_plain_and_streamed_requests_over_a_socket() {
    let pieces = ["Grüße ", "🦀 ", "日本語"];
    let mut steps: Vec<_> = pieces.iter().map(|p| text(p)).collect();
    steps.push(done(FinishReason::Stop, 4, 3));
    let engine = MockEngine::script(steps);
    let server = start(&engine, Config::default()).await;

    let health = call(server.addr, "GET", "/health", "").await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({"status": "ok"}));
    assert_eq!(call(server.addr, "GET", "/v1/models", "").await.json()["data"][0]["id"], "mock");

    let plain = call(server.addr, "POST", "/v1/chat/completions", &chat_body(json!({}))).await;
    assert_eq!(plain.status, 200);
    assert_eq!(plain.json()["choices"][0]["message"]["content"], pieces.concat());

    let streamed =
        call(server.addr, "POST", "/v1/chat/completions", &chat_body(json!({"stream": true})))
            .await;
    assert_eq!(streamed.status, 200);
    assert!(streamed.is("text/event-stream"));
    let stream = parse_sse(&streamed.body);
    assert!(stream.done);
    let joined: String =
        stream.chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(joined, pieces.concat());

    let bad = call(server.addr, "POST", "/v1/chat/completions", "{").await;
    assert_eq!(bad.status, 400);
    assert_eq!(bad.json()["error"]["type"], "invalid_request_error");

    server.stop().await.unwrap();
}

#[tokio::test]
async fn a_connection_that_closes_during_a_plain_request_cancels_it() {
    let engine = MockEngine::script(vec![Step::UntilCancelled]);
    let server = start(&engine, Config::default()).await;

    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client
        .write_all(&request_bytes("POST", "/v1/chat/completions", &chat_body(json!({}))))
        .await
        .unwrap();
    eventually("the request to reach the engine", || engine.submitted().len() == 1).await;
    assert!(engine.cancelled().is_empty());

    drop(client);

    eventually("hyper to notice the closed connection and the cancel to arrive", || {
        !engine.cancelled().is_empty()
    })
    .await;
    assert_eq!(engine.cancelled(), [engine.submitted()[0].id]);
    server.stop().await.unwrap();
}

#[tokio::test]
async fn a_connection_that_closes_during_a_stream_cancels_it() {
    let engine = MockEngine::script(vec![text("first"), Step::UntilCancelled]);
    let server = start(&engine, Config::default()).await;

    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client
        .write_all(&request_bytes(
            "POST",
            "/v1/chat/completions",
            &chat_body(json!({"stream": true})),
        ))
        .await
        .unwrap();
    read_until(&mut client, "\"first\"").await;
    assert!(engine.cancelled().is_empty());

    drop(client);

    eventually("the cancel", || !engine.cancelled().is_empty()).await;
    assert_eq!(engine.cancelled(), [engine.submitted()[0].id]);
    server.stop().await.unwrap();
}

#[tokio::test]
async fn an_idle_server_stops_at_once_and_refuses_new_connections() {
    let engine = MockEngine::script(vec![]);
    let server = start(&engine, Config::default()).await;
    let addr = server.addr;
    assert_eq!(call(addr, "GET", "/health", "").await.status, 200);

    let started = Instant::now();
    server.stop().await.unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "nothing was running, so nothing to wait for"
    );
    assert!(TcpStream::connect(addr).await.is_err(), "the listener is closed");
}

#[tokio::test]
async fn shutdown_lets_a_running_stream_finish() {
    let gate = Gate::default();
    let engine = MockEngine::script(vec![
        text("one"),
        Step::Wait(gate.clone()),
        text("two"),
        done(FinishReason::Stop, 1, 2),
    ]);
    let server = start(&engine, Config::default()).await;

    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client
        .write_all(&request_bytes(
            "POST",
            "/v1/chat/completions",
            &chat_body(json!({"stream": true})),
        ))
        .await
        .unwrap();
    let mut seen = read_until(&mut client, "\"one\"").await;

    server.shutdown.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!server.task.is_finished(), "a running request keeps the server up");

    gate.open();
    let mut rest = Vec::new();
    client.read_to_end(&mut rest).await.unwrap();
    seen.extend(rest);
    let reply = Reply::parse(&seen);
    let stream = parse_sse(&reply.body);
    assert!(stream.done, "the request ran to its end");
    assert!(reply.body.contains("two"));

    tokio::time::timeout(Duration::from_secs(10), server.task).await.unwrap().unwrap().unwrap();
    assert!(engine.cancelled().is_empty());
}

#[tokio::test]
async fn shutdown_gives_up_on_a_stuck_request_after_the_grace_period() {
    let engine = MockEngine::script(vec![Step::UntilCancelled]);
    let config = Config { shutdown_grace: Duration::from_millis(300), ..Config::default() };
    let server = start(&engine, config).await;

    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client
        .write_all(&request_bytes("POST", "/v1/chat/completions", &chat_body(json!({}))))
        .await
        .unwrap();
    eventually("the request to reach the engine", || engine.submitted().len() == 1).await;

    let started = Instant::now();
    server.stop().await.unwrap();
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(300), "the grace period was respected: {waited:?}");
    assert!(waited < Duration::from_secs(5), "and then the server stopped: {waited:?}");

    // Let the engine thread finish instead of waiting out its own timeout.
    drop(client);
    eventually("the cancel", || !engine.cancelled().is_empty()).await;
}

#[tokio::test]
async fn a_second_signal_ends_running_requests_and_tells_their_clients() {
    let engine = MockEngine::script(vec![text("one"), Step::UntilCancelled]);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (drain, drained) = oneshot::channel::<()>();
    let (hurry, hurried) = oneshot::channel::<()>();
    // The grace period alone would keep the server up for half a minute.
    let task = tokio::spawn(serve_models(
        listener,
        models_of(engine.clone(), ModelOptions::default()).await,
        Config::default(),
        async {
            let _ = drained.await;
        },
        async {
            let _ = hurried.await;
        },
    ));

    let mut client = TcpStream::connect(addr).await.unwrap();
    client
        .write_all(&request_bytes(
            "POST",
            "/v1/chat/completions",
            &chat_body(json!({"stream": true})),
        ))
        .await
        .unwrap();
    let mut seen = read_until(&mut client, "\"one\"").await;

    drain.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!task.is_finished(), "the first signal waits for the running request");
    assert!(engine.cancelled().is_empty());

    let started = Instant::now();
    hurry.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), task).await.unwrap().unwrap().unwrap();
    assert!(started.elapsed() < Duration::from_secs(3), "the second one does not");
    assert_eq!(engine.cancelled().len(), 1, "the request left the engine");

    // The client is told: an error object ends its stream, and no [DONE].
    let mut rest = Vec::new();
    client.read_to_end(&mut rest).await.unwrap();
    seen.extend(rest);
    let stream = parse_sse(&Reply::parse(&seen).body);
    assert!(!stream.done);
    assert_eq!(stream.chunks.last().unwrap()["error"]["code"], "cancelled");
}

/// A server that stops answers a client whose prompt is still being
/// tokenized in the engine, and the accepted request is cancelled once the
/// engine takes it (#402).
#[tokio::test]
async fn a_server_that_stops_answers_a_client_whose_prompt_is_tokenized() {
    let gate = Gate::default();
    let engine = MockEngine::script(vec![text("a"), done(FinishReason::Stop, 1, 1)]);
    engine.hold_submissions(&gate);
    let config = Config { shutdown_grace: Duration::from_millis(100), ..Config::default() };
    let server = start(&engine, config).await;

    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client
        .write_all(&request_bytes("POST", "/v1/chat/completions", &chat_body(json!({}))))
        .await
        .unwrap();
    eventually("the request to reach the engine", || engine.submitted().len() == 1).await;
    assert!(engine.cancelled().is_empty(), "the engine has not accepted it yet");

    server.stop().await.unwrap();

    let mut raw = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(10), client.read_to_end(&mut raw))
        .await
        .expect("the server answered the client")
        .unwrap();
    assert!(read > 0, "the client got no reply");
    let text = String::from_utf8_lossy(&raw);
    assert!(text.contains("cancelled"), "{text}");
    assert!(engine.cancelled().is_empty(), "the engine has not accepted it yet");

    gate.open();
    eventually("the cancel", || engine.cancelled().len() == 1).await;
    assert_eq!(engine.cancelled(), [engine.submitted()[0].id]);
}

#[tokio::test]
async fn an_error_status_line_reaches_a_real_client() {
    let engine =
        MockEngine::reject(EngineError::ContextOverflow { prompt_tokens: 9000, limit: 4096 });
    let server = start(&engine, Config::default()).await;
    let reply =
        call(server.addr, "POST", "/v1/chat/completions", &chat_body(json!({"stream": true})))
            .await;
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json()["error"]["code"], "context_length_exceeded");
    server.stop().await.unwrap();
}

fn decision(extra: Value) -> String {
    merged(
        json!({
            "model": "mock",
            "state": "Customer message: I was charged twice.",
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {"billing": null, "shipping": null}
                },
                "angry": {"type": "noul", "instructions": "Is the customer angry?"}
            }
        }),
        extra,
    )
}

/// Every option of every question equally likely.
fn ties(request: &DecisionRequest) -> DecisionOutcome {
    let answers =
        request.questions.iter().map(|q| q.answer(&vec![0.0; q.n_options()]).unwrap()).collect();
    let usage = Usage {
        prompt_tokens: 12,
        completion_tokens: request.questions.len() as u32,
        cached_prompt_tokens: 0,
        ..Usage::default()
    };
    DecisionOutcome::Decided(DecisionResult { answers, usage, prefix_tokens: 4 })
}

#[tokio::test]
async fn a_decision_is_answered_on_its_own_connection_while_a_stream_is_open() {
    let gate = Gate::default();
    let engine = MockEngine::both(
        Plan::Script(vec![
            text("first"),
            Step::Wait(gate.clone()),
            text("second"),
            done(FinishReason::Stop, 1, 2),
        ]),
        DecisionPlan::Script(vec![deliver_with(ties)]),
    );
    let server = start(&engine, Config::default()).await;

    // The stream is open on one connection and stuck behind the gate.
    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client
        .write_all(&request_bytes(
            "POST",
            "/v1/chat/completions",
            &chat_body(json!({"stream": true})),
        ))
        .await
        .unwrap();
    let mut seen = read_until(&mut client, "\"first\"").await;
    eventually("the engine to have sent the first piece", || engine.sends() == [true]).await;

    // Another connection asks a question and gets its answer meanwhile.
    let reply = call(server.addr, "POST", "/v1/systemone", &decision(json!({}))).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(reply.is("application/json"));
    let answer = reply.json();
    assert_eq!(answer["model"], "mock");
    assert_eq!(answer["answers"]["route"]["choice"], "billing", "a tie goes to the first option");
    assert_eq!(answer["answers"]["angry"]["noul"], 0.5);
    assert_eq!(answer["usage"], json!({"input_tokens": 12, "output_tokens": 2}));
    assert_eq!(engine.sends(), [true], "the stream was still stuck when the decision was answered");

    // The stream then finishes with everything in it.
    gate.open();
    let mut rest = Vec::new();
    client.read_to_end(&mut rest).await.unwrap();
    seen.extend(rest);
    let reply = Reply::parse(&seen);
    let stream = parse_sse(&reply.body);
    assert!(stream.done, "the stream ran to its end");
    let joined: String =
        stream.chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(joined, "firstsecond");
    assert!(engine.cancelled().is_empty());
    server.stop().await.unwrap();
}

/// The compile places are one per process, so the tests that hold both take turns.
static COMPILE_TESTS: Mutex<()> = Mutex::const_new(());

/// A client that leaves while its compile is still going must not free its compile place: at
/// most two compiles run at once, also for abandoned requests.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn abandoned_compiles_stay_at_two() {
    let _serial = COMPILE_TESTS.lock().await;
    let body = chat_body(json!({"response_format": {"type": "json_schema",
        "json_schema": {"name": "x", "schema": {"type": "object"}}}}));
    let gate = Gate::default();
    let engine = MockEngine::script(vec![text("a"), done(FinishReason::Stop, 1, 1)]);
    engine.hold_submissions(&gate);
    let server = start(&engine, Config::default()).await;
    let mut clients = Vec::new();
    for i in 0..12 {
        let mut client = TcpStream::connect(server.addr).await.unwrap();
        client.write_all(&request_bytes("POST", "/v1/chat/completions", &body)).await.unwrap();
        if i < 2 {
            eventually("the request to reach the engine", || engine.submitted().len() == i + 1)
                .await;
        } else {
            // The old code freed a place when a client left and let this request in; the fixed
            // code waits for a place until the compile (held in the blocking closure) ends.
            let _ = tokio::time::timeout(
                Duration::from_millis(100),
                eventually("the abandoned request to submit", || engine.submitted().len() == i + 1),
            )
            .await;
        }
        clients.push(client);
        drop(clients.remove(0));
    }
    let most = engine.submitted().len();
    gate.open();
    assert!(most <= 2, "{most} compiles run at once");
    drop(clients);
    server.stop().await.unwrap();
}

#[tokio::test]
async fn a_connection_that_closes_during_a_decision_cancels_it() {
    let engine = MockEngine::deciding(DecisionPlan::Script(vec![DecisionStep::UntilCancelled]));
    let server = start(&engine, Config::default()).await;

    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client.write_all(&request_bytes("POST", "/v1/systemone", &decision(json!({})))).await.unwrap();
    eventually("the decision to reach the engine", || engine.decided().len() == 1).await;
    assert!(engine.cancelled().is_empty());

    drop(client);

    eventually("hyper to notice the closed connection and the cancel to arrive", || {
        !engine.cancelled().is_empty()
    })
    .await;
    assert_eq!(engine.cancelled(), [engine.decided()[0].id]);
    server.stop().await.unwrap();
}

#[tokio::test]
async fn shutdown_lets_a_running_decision_finish() {
    let gate = Gate::default();
    let engine = MockEngine::deciding(DecisionPlan::Script(vec![
        DecisionStep::Wait(gate.clone()),
        deliver_with(ties),
    ]));
    let server = start(&engine, Config::default()).await;
    let mut client = TcpStream::connect(server.addr).await.unwrap();
    client.write_all(&request_bytes("POST", "/v1/systemone", &decision(json!({})))).await.unwrap();
    eventually("the decision to reach the engine", || engine.decided().len() == 1).await;

    server.shutdown.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!server.task.is_finished(), "a running decision keeps the server up");

    gate.open();
    let mut raw = Vec::new();
    client.read_to_end(&mut raw).await.unwrap();
    let reply = Reply::parse(&raw);
    assert_eq!(reply.status, 200, "the decision ran to its end: {}", reply.body);
    assert_eq!(reply.json()["answers"]["angry"]["noul"], 0.5);
    tokio::time::timeout(Duration::from_secs(10), server.task).await.unwrap().unwrap().unwrap();
    assert!(engine.cancelled().is_empty());
}

fn asks(message: &str) -> String {
    chat_body(
        json!({"messages": [{"role": "user", "content": message}], "response_format": {"type": "json_schema",
        "json_schema": {"name": "x", "schema": {"type": "object"}}}}),
    )
}

async fn send_stream(addr: SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut client = TcpStream::connect(addr).await.unwrap();
    client.write_all(&request_bytes("POST", path, body)).await.unwrap();
    client
}

fn submitted_names(engine: &MockEngine) -> Vec<String> {
    engine
        .submitted()
        .iter()
        .map(|request| {
            let text = format!("{:?}", request.prompt);
            ["msg-one", "msg-two", "msg-three", "msg-four", "msg-five", "msg-plain"]
                .iter()
                .find(|name| text.contains(**name))
                .unwrap()
                .to_string()
        })
        .collect()
}

/// Both places held: a waiting client that leaves never compiles, while a plain request and a
/// decision pass, and the two remaining structured requests run once the gate opens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compile_places_hold_structured_requests_while_plain_and_decisions_pass() {
    let _serial = COMPILE_TESTS.lock().await;
    let gate = Gate::default();
    let engine = MockEngine::script(vec![text("a"), done(FinishReason::Stop, 1, 1)]);
    engine.hold_submissions(&gate);
    let server = start(&engine, Config::default()).await;
    let mut kept = Vec::new();
    for (i, name) in ["msg-one", "msg-two"].iter().enumerate() {
        kept.push(send_stream(server.addr, "/v1/chat/completions", &asks(name)).await);
        eventually("in the engine", || engine.submitted().len() == i + 1).await;
    }
    let leaving = send_stream(server.addr, "/v1/chat/completions", &asks("msg-three")).await;
    // No condition shows that a request is waiting for a compile place before the gate opens.
    tokio::time::sleep(Duration::from_millis(100)).await;
    kept.push(send_stream(server.addr, "/v1/chat/completions", &asks("msg-four")).await);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let _plain = send_stream(
        server.addr,
        "/v1/chat/completions",
        &chat_body(json!({"messages": [{"role": "user", "content": "msg-plain"}]})),
    )
    .await;
    eventually("a plain request passes", || engine.submitted().len() == 3).await;
    kept.push(send_stream(server.addr, "/v1/chat/completions", &asks("msg-five")).await);
    let _decision = send_stream(server.addr, "/v1/systemone", &decision(json!({}))).await;
    eventually("a decision passes", || engine.decided().len() == 1).await;
    drop(leaving);
    // No condition shows that hyper noticed the closed connection while the request waits.
    tokio::time::sleep(Duration::from_millis(200)).await;
    gate.open();
    eventually("the others", || engine.submitted().len() == 5).await;
    for client in &mut kept {
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).await.unwrap();
        assert!(
            String::from_utf8_lossy(&raw).starts_with("HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&raw)
        );
    }
    // Both places come free at once, so the last two may overtake each other.
    let mut names = submitted_names(&engine);
    names[3..].sort();
    assert_eq!(names, ["msg-one", "msg-two", "msg-plain", "msg-five", "msg-four"]);
    server.stop().await.unwrap();
}

/// A server that stops answers a request waiting for a compile place as cancelled and gives the
/// two places back when the gate opens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_that_stops_answers_a_waiting_compile() {
    let _serial = COMPILE_TESTS.lock().await;
    let gate = Gate::default();
    let engine = MockEngine::script(vec![text("a"), done(FinishReason::Stop, 1, 1)]);
    engine.hold_submissions(&gate);
    let server =
        start(&engine, Config { shutdown_grace: Duration::from_millis(100), ..Config::default() })
            .await;
    let _one = send_stream(server.addr, "/v1/chat/completions", &asks("msg-one")).await;
    let _two = send_stream(server.addr, "/v1/chat/completions", &asks("msg-two")).await;
    eventually("two in the engine", || engine.submitted().len() == 2).await;
    let mut waiting = send_stream(server.addr, "/v1/chat/completions", &asks("msg-three")).await;
    // No condition shows that a request is waiting for a compile place before shutdown.
    tokio::time::sleep(Duration::from_millis(100)).await;
    server.stop().await.unwrap();
    let mut raw = Vec::new();
    waiting.read_to_end(&mut raw).await.unwrap();
    assert!(
        String::from_utf8_lossy(&raw).contains("cancelled"),
        "{}",
        String::from_utf8_lossy(&raw)
    );
    gate.open();
    eventually("both cancelled", || engine.cancelled().len() == 2).await;
    assert_eq!(engine.submitted().len(), 2);
}

/// A panic in the engine thread holding a compile place gives both places back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_panic_gives_the_compile_places_back() {
    let _serial = COMPILE_TESTS.lock().await;
    let gate = Gate::default(); // never opened: the engine's gate times out and panics after 10 s
    let engine = MockEngine::script(vec![text("a"), done(FinishReason::Stop, 1, 1)]);
    engine.hold_submissions(&gate);
    let server = start(&engine, Config::default()).await;
    let mut held = vec![
        send_stream(server.addr, "/v1/chat/completions", &asks("msg-one")).await,
        send_stream(server.addr, "/v1/chat/completions", &asks("msg-two")).await,
    ];
    eventually("two in the engine", || engine.submitted().len() == 2).await;
    for client in &mut held {
        let mut raw = Vec::new();
        tokio::time::timeout(Duration::from_secs(15), client.read_to_end(&mut raw))
            .await
            .expect("the panicking engine answered")
            .unwrap();
        let text = String::from_utf8_lossy(&raw);
        assert!(text.starts_with("HTTP/1.1 500"), "{text}");
    }
    let opened = Gate::default();
    opened.open();
    engine.hold_submissions(&opened);
    let mut client = send_stream(server.addr, "/v1/chat/completions", &asks("msg-three")).await;
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), client.read_to_end(&mut raw))
        .await
        .expect("the places are free")
        .unwrap();
    assert!(String::from_utf8_lossy(&raw).starts_with("HTTP/1.1 200"));
    server.stop().await.unwrap();
}
