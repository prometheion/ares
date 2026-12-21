//! What llama.cpp's web UI calls (its chat app at commit f6d944f6d, see
//! `docs/dev/studies/llama-webui-routes.md`), replayed against the server over
//! the real runtime with the synthetic model on a host executor: the calls it
//! makes when the page opens, a streamed chat with its conversation header and
//! its settings as they come, the replay of that stream after a reload, the
//! stop, and the prompt-only request that fills the prompt cache.
//!
//! Every answer must be one the UI takes: none of them a 404 or a 400.

mod common;

use std::sync::Arc;
use std::time::Duration;

use ares_api::{Engine, Prompt};
use ares_runtime::testing::HostExecutor;
use ares_runtime::{Runtime, RuntimeConfig, Split, SyntheticConfig, SyntheticModel};
use ares_server::options::ModelOptions;
use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use common::*;
use futures_util::StreamExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";

async fn served() -> Router {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 2048;
    config.eos = Some(u32::from(b'~'));
    let model = Arc::new(SyntheticModel::new(config).unwrap());
    let config = RuntimeConfig {
        pages: 4096,
        cells_per_page: 16,
        max_slots: 4,
        window_rows: 1,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
        .with_row_cost(Duration::from_millis(2), Duration::from_micros(50));
    let runtime = Runtime::start(model, Box::new(host), config).unwrap();
    let engine: Arc<dyn Engine> =
        Arc::new(runtime.with_chat_template(Some("{{ messages }}".into())));
    router_of(engine, ModelOptions::default(), ares_server::Config::default()).await
}

fn request(
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    match body {
        Some(body) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    }
}

async fn send(
    app: &Router,
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> axum::response::Response {
    app.clone().oneshot(request(method, path, headers, body)).await.unwrap()
}

async fn text_of(response: axum::response::Response) -> String {
    body_text(response).await
}

/// The body of a chat request as the UI sends it for a streamed reply, with the
/// settings it sends when they are on (`ChatService.sendMessage`).
/// A chat as the page sends it with one model served: it sends no `model`.
fn chat(content: &str, extra: Value) -> Value {
    let mut body = json!({
        "messages": [{"role": "user", "content": content}],
        "stream": true,
        "return_progress": true,
        "sse_ping_interval": 1,
        "reasoning_format": "auto",
        "reasoning_control": true,
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.95,
        "min_p": 0.05,
        "typ_p": 1,
        "xtc_probability": 0,
        "xtc_threshold": 0.1,
        "repeat_last_n": 64,
        "repeat_penalty": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "dry_multiplier": 0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": 64,
        "samplers": ["top_k", "typ_p", "top_p", "min_p", "temperature"],
        "backend_sampling": false,
        "timings_per_token": true,
        "max_tokens": 24,
    });
    for (name, value) in extra.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}

#[tokio::test]
async fn the_calls_a_page_makes_when_it_opens_are_answered() {
    let app = served().await;
    let key = ("x-ares-test", "page");

    // The server's properties, without loading anything.
    let response = send(&app, Method::GET, "/props?autoload=false", &[key], None).await;
    let (status, props) = json(response).await;
    assert_eq!(status, StatusCode::OK, "{props}");
    assert_eq!(props["role"], "model");
    assert_eq!(props["model_alias"], "synthetic");
    assert_eq!(props["total_slots"], 4);
    // The mock template declares no calls of tools: the agent mode of the page
    // is for a model that has them.
    assert_eq!(props["ui_agent"], false);
    assert_eq!(props["cors_proxy_enabled"], false);
    assert_eq!(props["modalities"], json!({"vision": false, "audio": false, "video": false}));
    assert_eq!(props["default_generation_settings"]["n_ctx"], 2048);
    assert!(props["build_info"].is_string());

    let (status, models) = json(send(&app, Method::GET, "/v1/models", &[], None).await).await;
    assert_eq!(status, StatusCode::OK, "{models}");
    assert_eq!(models["data"][0]["id"], "synthetic");

    // The tools the server runs itself: none.
    let (status, tools) = json(send(&app, Method::GET, "/tools", &[], None).await).await;
    assert_eq!((status, tools), (StatusCode::OK, json!([])));

    // The streams of the conversations in the sidebar: none yet.
    let ask = json!({"conversation_ids": ["c-1", "c-2"]});
    let (status, found) =
        json(send(&app, Method::POST, "/v1/streams/lookup", &[], Some(&ask)).await).await;
    assert_eq!((status, found), (StatusCode::OK, json!([])));

    // The slots, which the UI reads before it sends a prompt only.
    let (status, slots) = json(send(&app, Method::GET, "/slots", &[], None).await).await;
    assert_eq!(status, StatusCode::OK, "{slots}");
    let slots = slots.as_array().unwrap();
    assert_eq!(slots.len(), 4);
    for (id, slot) in slots.iter().enumerate() {
        assert_eq!(slot["id"], id);
        assert_eq!(slot["n_ctx"], 2048);
        assert_eq!(slot["is_processing"], false);
    }
    assert_eq!(send(&app, Method::GET, "/health", &[], None).await.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_chat_without_a_model_is_the_one_model_and_a_named_one_answers_the_same() {
    // llama-chat sends no `model` when `/props` says role "model" (issue 132).
    let app = served().await;
    let plain = chat("the quick brown fox", json!({"stream": false, "max_tokens": 8}));
    for (how, extra) in [
        ("no model", json!({})),
        ("an empty model", json!({"model": ""})),
        ("the model's id", json!({"model": "synthetic"})),
    ] {
        let mut body = plain.clone();
        for (name, value) in extra.as_object().unwrap() {
            body[name] = value.clone();
        }
        let (status, answer) = json(send(&app, Method::POST, CHAT, &[], Some(&body)).await).await;
        assert_eq!(status, StatusCode::OK, "{how}: {answer}");
        assert_eq!(answer["model"], "synthetic", "{how}: {answer}");
    }
    // The pre-fill after a message and after a compaction has no model either.
    let warm = json!({"messages": plain["messages"], "n_predict": 0, "stream": false});
    let (status, answer) = json(send(&app, Method::POST, CHAT, &[], Some(&warm)).await).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    // The control of the page's stop button, too.
    let control = json!({"id": "chatcmpl-0", "action": "reasoning_end"});
    let (status, _) =
        json(send(&app, Method::POST, "/v1/chat/completions/control", &[], Some(&control)).await)
            .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn what_the_server_does_not_have_is_refused_by_name_and_not_found() {
    let app = served().await;
    // No tool runs here: the UI reads a 403 as "the server's tools are off".
    let run = json!({"tool": "read_file", "params": {}});
    let (status, error) = json(send(&app, Method::POST, "/tools", &[], Some(&run)).await).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{error}");
    assert!(error["error"]["message"].as_str().unwrap().contains("no tools"), "{error}");
    // Models are not downloaded.
    let download = json!({"model": "org/model:Q4_K_M", "sidecars": []});
    for method in [Method::POST, Method::DELETE] {
        let (status, error) = json(send(&app, method, "/models", &[], Some(&download)).await).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{error}");
        assert!(error["error"]["message"].as_str().unwrap().contains("download"), "{error}");
    }
    // The stream of a conversation that has none, and a bad offset.
    let missing = send(&app, Method::GET, "/v1/stream?conv_id=nobody", &[], None).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let none = send(&app, Method::GET, "/v1/stream", &[], None).await;
    assert_eq!(none.status(), StatusCode::BAD_REQUEST);
    let none = send(&app, Method::DELETE, "/v1/stream", &[], None).await;
    assert_eq!(none.status(), StatusCode::BAD_REQUEST);
}

/// The text of a stream the UI reads, as the bytes it counts its offset in.
async fn streamed_with(app: &Router, conversation: &str, extra: Value) -> String {
    let body = chat("the quick brown fox", extra);
    let response =
        send(app, Method::POST, CHAT, &[("x-conversation-id", conversation)], Some(&body)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "text/event-stream");
    text_of(response).await
}

#[tokio::test]
async fn a_streamed_chat_can_be_read_again_from_any_byte_and_stopped() {
    let app = served().await;
    let whole = streamed_with(&app, "conv-1", json!({})).await;
    let stream = parse_sse(&whole);
    assert!(stream.done, "{whole}");
    assert!(stream.chunks.iter().any(|chunk| chunk.get("prompt_progress").is_some()));
    assert!(stream.chunks.iter().any(|chunk| chunk.get("timings").is_some()));

    // The sidebar's lookup says the stream is done and how long it was.
    let ask = json!({"conversation_ids": ["conv-1", "other"]});
    let (status, found) =
        json(send(&app, Method::POST, "/v1/streams/lookup", &[], Some(&ask)).await).await;
    assert_eq!(status, StatusCode::OK, "{found}");
    let found = found.as_array().unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0]["conversation_id"], "conv-1");
    assert_eq!(found[0]["is_done"], true);
    assert_eq!(found[0]["total_bytes"], whole.len());
    assert!(found[0]["started_at"].as_u64().unwrap() > 0);
    assert!(found[0]["completed_at"].as_u64().unwrap() >= found[0]["started_at"].as_u64().unwrap());

    // The page after a reload asks for the stream from the byte it had got to.
    for from in [0, 1, whole.len() / 2, whole.len() - 1, whole.len()] {
        let again =
            send(&app, Method::GET, &format!("/v1/stream?conv_id=conv-1&from={from}"), &[], None)
                .await;
        assert_eq!(again.status(), StatusCode::OK);
        assert_eq!(again.headers()[header::CONTENT_TYPE], "text/event-stream");
        assert_eq!(text_of(again).await, whole[from..], "from {from}");
    }
    let without = send(&app, Method::GET, "/v1/stream?conv_id=conv-1", &[], None).await;
    assert_eq!(text_of(without).await, whole);
    let bad = send(&app, Method::GET, "/v1/stream?conv_id=conv-1&from=x", &[], None).await;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    // The stop is the same for a stream that is over, and for one that is not there.
    let stop = send(&app, Method::DELETE, "/v1/stream?conv_id=conv-1", &[], None).await;
    assert_eq!(stop.status(), StatusCode::NO_CONTENT);
    let gone = send(&app, Method::GET, "/v1/stream?conv_id=conv-1", &[], None).await;
    assert_eq!(gone.status(), StatusCode::NOT_FOUND);
    let again = send(&app, Method::DELETE, "/v1/stream?conv_id=conv-1", &[], None).await;
    assert_eq!(again.status(), StatusCode::NO_CONTENT);

    // A request without the header leaves no stream to find.
    let plain = send(&app, Method::POST, CHAT, &[], Some(&chat("hello there", json!({})))).await;
    assert_eq!(plain.status(), StatusCode::OK);
    assert!(parse_sse(&text_of(plain).await).done);
    let ask = json!({"conversation_ids": [""]});
    let (_, found) =
        json(send(&app, Method::POST, "/v1/streams/lookup", &[], Some(&ask)).await).await;
    assert_eq!(found, json!([]));
}

#[tokio::test]
async fn a_chat_goes_on_when_the_page_goes_away_and_the_page_gets_the_rest_back() {
    let app = served().await;
    let body = chat("the quick brown fox jumps", json!({"max_tokens": 40}));
    let response =
        send(&app, Method::POST, CHAT, &[("x-conversation-id", "conv-2::synthetic")], Some(&body))
            .await;
    assert_eq!(response.status(), StatusCode::OK);
    // The page reads the first bytes, and is reloaded.
    let mut stream = response.into_body().into_data_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.is_empty());
    drop(stream);

    // The stream is looked for by the conversation's id without the model, and
    // goes on to its end.
    let ask = json!({"conversation_ids": ["conv-2"]});
    let mut done = Value::Null;
    for _ in 0..200 {
        let (_, found) =
            json(send(&app, Method::POST, "/v1/streams/lookup", &[], Some(&ask)).await).await;
        if found[0]["is_done"] == true {
            done = found[0].clone();
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(done["conversation_id"], "conv-2::synthetic", "the stream ended");
    let total = usize::try_from(done["total_bytes"].as_u64().unwrap()).unwrap();
    assert!(total > first.len(), "the page got only the start of it");

    let rest = send(
        &app,
        Method::GET,
        &format!("/v1/stream?conv_id=conv-2%3A%3Asynthetic&from={}", first.len()),
        &[],
        None,
    )
    .await;
    assert_eq!(rest.status(), StatusCode::OK);
    let rest = text_of(rest).await;
    assert_eq!(first.len() + rest.len(), total);
    assert!(rest.contains("[DONE]"), "{rest}");
    let all = [String::from_utf8_lossy(&first).into_owned(), rest].concat();
    let stream = parse_sse(&all);
    assert!(stream.done);
    let last =
        stream.chunks.iter().rev().find(|chunk| chunk["choices"][0]["finish_reason"].is_string());
    assert!(last.is_some(), "the stream ends with its reason: {all}");
}

#[tokio::test]
async fn a_stop_ends_a_chat_that_is_still_running() {
    let app = served().await;
    let body = chat("the quick brown fox jumps", json!({"max_tokens": 500}));
    let response =
        send(&app, Method::POST, CHAT, &[("x-conversation-id", "conv-3")], Some(&body)).await;
    let mut stream = response.into_body().into_data_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.is_empty());
    let stop = send(&app, Method::DELETE, "/v1/stream?conv_id=conv-3", &[], None).await;
    assert_eq!(stop.status(), StatusCode::NO_CONTENT);
    // The page's body ends, short of the 500 tokens, and nothing is left to find.
    let ended = tokio::time::timeout(Duration::from_secs(5), async {
        let mut bytes = first.len();
        while let Some(chunk) = stream.next().await {
            bytes += chunk.map_or(0, |chunk| chunk.len());
        }
        bytes
    })
    .await
    .expect("a stop ends the body");
    assert!(ended < 20_000, "{ended} bytes");
    let ask = json!({"conversation_ids": ["conv-3"]});
    let (_, found) =
        json(send(&app, Method::POST, "/v1/streams/lookup", &[], Some(&ask)).await).await;
    assert_eq!(found, json!([]));
}

#[tokio::test]
async fn a_request_that_fails_leaves_no_stream_behind() {
    let app = served().await;
    let body = chat("hi", json!({"temperature": -1}));
    let response =
        send(&app, Method::POST, CHAT, &[("x-conversation-id", "conv-4")], Some(&body)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let missing = send(&app, Method::GET, "/v1/stream?conv_id=conv-4", &[], None).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    // A prompt that does not fit fails after the request was read.
    let body = chat(&"word ".repeat(5000), json!({}));
    let response =
        send(&app, Method::POST, CHAT, &[("x-conversation-id", "conv-4")], Some(&body)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let missing = send(&app, Method::GET, "/v1/stream?conv_id=conv-4", &[], None).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    // An id that is no id is refused, not dropped.
    let long = "c".repeat(600);
    let body = chat("hi", json!({}));
    let response =
        send(&app, Method::POST, CHAT, &[("x-conversation-id", long.as_str())], Some(&body)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_prompt_only_request_fills_the_cache_and_writes_nothing() {
    let app = served().await;
    let prompt = "the quick brown fox jumps over the lazy dog ".repeat(7);
    let body = json!({
        "model": "synthetic",
        "messages": [{"role": "user", "content": prompt}],
        "n_predict": 0,
        "stream": false,
    });
    let (status, answer) = json(send(&app, Method::POST, CHAT, &[], Some(&body)).await).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let choice = &answer["choices"][0];
    assert_eq!(choice["message"]["content"], "", "{answer}");
    assert_eq!(choice["finish_reason"], "length");
    assert_eq!(answer["usage"]["completion_tokens"], 0);
    let prompt_tokens = answer["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 300, "{answer}");
    assert_eq!(answer["timings"]["predicted_n"], 0);
    assert_eq!(answer["timings"]["cache_n"], 0, "nothing was cached yet");

    // The next turn is a request like any other. (The synthetic model has no
    // prompt cache to find its prompt in: `real_webui.rs` checks that, on the
    // synthetic model.)
    let next = json!({
        "model": "synthetic",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4,
        "stream": false,
    });
    let (status, answer) = json(send(&app, Method::POST, CHAT, &[], Some(&next)).await).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(answer["usage"]["completion_tokens"], 4);

    // It is no stream, and no more than one completion; `max_tokens: 0` is
    // still OpenAI's refusal.
    for extra in [json!({"stream": true}), json!({"n": 2})] {
        let mut body = body.clone();
        for (name, value) in extra.as_object().unwrap() {
            body[name] = value.clone();
        }
        let response = send(&app, Method::POST, CHAT, &[], Some(&body)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{extra}");
    }
    let zero = json!({"model": "synthetic", "messages": [{"role": "user", "content": "x"}], "max_tokens": 0});
    let response = send(&app, Method::POST, CHAT, &[], Some(&zero)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// The tools of the page's agent mode, as the page defines them
/// (`ui/apps/chat/src/lib/constants`: `get-datetime.ts`, `sandbox-tool.ts`,
/// `search-chats.ts` at f6d944f6d): an empty list of properties, a number and
/// a string, arrays of strings, enums, booleans.
fn pages_tools() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "browser_get_datetime",
            "description": "Returns the current local date and time in ISO 8601 format, with the IANA time zone name",
            "parameters": {"type": "object", "properties": {}, "required": []}}},
        {"type": "function", "function": {
            "name": "browser_sandbox",
            "description": "Execute JS in a sandboxed browser worker (no DOM/page access).",
            "parameters": {"type": "object", "required": ["code"], "properties": {
                "code": {"type": "string", "description": "JavaScript source to execute"},
                "timeout_ms": {"type": "number", "description": "Execution timeout in milliseconds"}}}}},
        {"type": "function", "function": {
            "name": "browser_search_chats",
            "description": "Find and read the user's other saved chats (read-only).",
            "parameters": {"type": "object", "properties": {
                "by_conv_ids": {"type": "array", "items": {"type": "string"}, "description": "Only these chats"},
                "by_matches": {"type": "array", "items": {"type": "string"}, "description": "LIKE patterns"},
                "from_timestamp": {"type": "string", "description": "Only messages at or after this time"},
                "include_current": {"type": "boolean", "description": "Also include the current chat"},
                "limit_chats": {"type": "number"},
                "message_selection": {"type": "string", "enum": ["latest", "earliest", "matching"]},
                "order_timestamp": {"type": "string", "enum": ["asc", "desc"]},
                "to_timestamp": {"type": "string"}}}}},
    ])
}

#[tokio::test]
async fn the_tools_of_the_pages_agent_mode_and_its_history_of_calls_are_accepted() {
    let engine = counting();
    let app = app(&engine).await;
    // The first turn, as the page sends it with the tools it defines.
    let mut body = chat("What time is it?", json!({"model": "mock", "tools": pages_tools()}));
    body["stream"] = json!(true);
    let response =
        send(&app, Method::POST, CHAT, &[("x-conversation-id", "agent-1")], Some(&body)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(parse_sse(&text_of(response).await).done);
    let Prompt::Chat { tools, .. } = &engine.submitted()[0].prompt else { panic!("a chat prompt") };
    assert_eq!(serde_json::to_value(tools).unwrap().as_array().map(Vec::len), Some(3));

    // The turn after the call: the assistant's call and the tool's answer, with
    // the reasoning of the first turn sent back, as the page sends them.
    let next = json!({
        "model": "mock",
        "stream": false,
        "tools": pages_tools(),
        "messages": [
            {"role": "user", "content": "What time is it?"},
            {"role": "assistant", "content": "", "reasoning_content": "I need the time.",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "browser_get_datetime", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "2026-11-29T12:00:00+01:00"},
        ],
    });
    let (status, answer) = json(send(&app, Method::POST, CHAT, &[], Some(&next)).await).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
}
