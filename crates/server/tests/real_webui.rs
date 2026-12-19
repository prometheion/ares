//! The calls of llama.cpp's web UI against the synthetic served `qwen35` model
//! on a GPU by default (the real Qwen3.5-0.8B when `ARES_TEST_QWEN35_0_8B`
//! names it; the same calls as `webui.rs`, whose host model means nothing):
//! the page's properties, a streamed chat with thinking and a tool, the
//! stream read again from a byte, a prompt-only request that fills the prompt
//! cache, the stop, and the thresholds of the loop guard. Lines that start
//! with `RES` say what the model did.
//!
//! The server runs in this process over the real engine (requests go through
//! the router without a socket). Needs `ARES_TEST_CUDA=1`; `ARES_TEST_DEVICE`
//! names the device (default 0). The synthetic model needs no file; real
//! model-quality assertions are kept for a real file (`ARES_TEST_QWEN35_0_8B`
//! or `ARES_TEST_API_MODEL`). With `ARES_TEST_API_MODEL` the tests run on that
//! file instead, loaded as `ares --model` loads it (Flash-Next, Qwen4-35B-A3B,
//! the 27B: see `gpu/mod.rs`).
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_QWEN35_0_8B=Qwen3.5-0.8B-Q4_K_M.gguf \
//!     cargo test --release -p ares-server --test real_webui -- --test-threads=1 --nocapture
//! ```

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, header};
use gpu::Served;
use serde_json::{Value, json};
use tower::ServiceExt;

mod common;
mod gpu;

const CHAT: &str = "/v1/chat/completions";

async fn call(
    app: &Router,
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> (u16, String) {
    let mut builder = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = match body {
        Some(body) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn get_json(app: &Router, path: &str) -> Value {
    let (status, text) = call(app, Method::GET, path, &[], None).await;
    assert_eq!(status, 200, "{path}: {text}");
    serde_json::from_str(&text).unwrap()
}

fn weather() -> Value {
    json!([{"type": "function", "function": {
        "name": "get_weather",
        "description": "The weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}])
}

/// The chunks of a stream, and whether it ended with `[DONE]`.
fn chunks(text: &str) -> (Vec<Value>, bool) {
    let mut done = false;
    let mut chunks = Vec::new();
    for event in text.split("\n\n") {
        for data in event.lines().filter_map(|line| line.strip_prefix("data: ")) {
            if data == "[DONE]" {
                done = true;
            } else {
                chunks.push(serde_json::from_str(data).expect("a chunk is JSON"));
            }
        }
    }
    (chunks, done)
}

#[tokio::test(flavor = "multi_thread")]
async fn the_page_opens_chats_with_thinking_and_tools_and_reads_its_stream_again() {
    let Some(served) = Served::any(None).await else { return };
    let app = &served.app;

    // What the page asks when it opens.
    let props = get_json(app, "/props?autoload=false").await;
    println!("RES props: {props}");
    assert_eq!(props["role"], "model");
    assert_eq!(props["model_alias"], "q");
    assert!(props["total_slots"].as_u64().unwrap() >= 1);
    let levels = props["chat_template_caps"]["reasoning_effort_levels"].as_array();
    assert!(levels.is_some(), "a template that thinks says its efforts: {props}");
    assert_eq!(props["modalities"]["audio"], false);
    assert_eq!(get_json(app, "/v1/models").await["data"][0]["id"], "q");
    assert_eq!(get_json(app, "/tools").await, json!([]));
    let slots = get_json(app, "/slots").await;
    assert!(slots.as_array().unwrap().iter().all(|slot| slot["is_processing"] == false));
    let (status, found) = call(
        app,
        Method::POST,
        "/v1/streams/lookup",
        &[],
        Some(&json!({"conversation_ids": ["real-1"]})),
    )
    .await;
    assert_eq!((status, found.as_str()), (200, "[]"));

    // A chat with thinking and a tool, as the page sends it.
    // The page sends no `model` when one model is served.
    let body = json!({
        "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
        "stream": true, "return_progress": true, "sse_ping_interval": 1,
        "reasoning_format": "auto", "reasoning_control": true,
        "chat_template_kwargs": {"enable_thinking": true},
        "tools": weather(),
        "temperature": 0, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "typ_p": 1,
        "samplers": ["top_k", "typ_p", "top_p", "min_p", "temperature"],
        "timings_per_token": true, "backend_sampling": false,
        "max_tokens": 400,
    });
    let (status, whole) =
        call(app, Method::POST, CHAT, &[("x-conversation-id", "real-1::q")], Some(&body)).await;
    assert_eq!(status, 200, "{whole}");
    let (sent, done) = chunks(&whole);
    assert!(done, "{whole}");
    let delta = |name: &str| {
        sent.iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"][name].as_str())
            .collect::<String>()
    };
    println!("RES thinking: {:?}", delta("reasoning_content"));
    println!("RES answer: {:?}", delta("content"));
    assert!(!delta("reasoning_content").is_empty(), "the model thinks: {whole}");
    assert!(sent.iter().any(|chunk| chunk.get("prompt_progress").is_some()));
    assert!(sent.iter().any(|chunk| chunk.get("timings").is_some()));
    let calls = sent.iter().any(|chunk| chunk["choices"][0]["delta"]["tool_calls"].is_array());
    println!("RES the model called the tool: {calls}");

    // The sidebar finds the stream by the conversation's id, and the page
    // that was reloaded reads it from the byte it had.
    let (_, found) = call(
        app,
        Method::POST,
        "/v1/streams/lookup",
        &[],
        Some(&json!({"conversation_ids": ["real-1"]})),
    )
    .await;
    let found: Value = serde_json::from_str(&found).unwrap();
    assert_eq!(found[0]["conversation_id"], "real-1::q");
    assert_eq!(found[0]["is_done"], true);
    assert_eq!(found[0]["total_bytes"], whole.len());
    for from in [0, whole.len() / 3, whole.len()] {
        let path = format!("/v1/stream?conv_id=real-1%3A%3Aq&from={from}");
        let (status, again) = call(app, Method::GET, &path, &[], None).await;
        assert_eq!(status, 200);
        assert_eq!(again, whole[from..], "from {from}");
    }
    // The thinking cannot be ended any more: the reply is over.
    let control = json!({"id": sent[0]["id"], "action": "reasoning_end"});
    let (status, text) =
        call(app, Method::POST, "/v1/chat/completions/control", &[], Some(&control)).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["success"], false);
    let (status, _) =
        call(app, Method::DELETE, "/v1/stream?conv_id=real-1%3A%3Aq", &[], None).await;
    assert_eq!(status, 204);
    let (status, _) = call(app, Method::GET, "/v1/stream?conv_id=real-1%3A%3Aq", &[], None).await;
    assert_eq!(status, 404);
}

/// The page sends the conversation again with `n_predict: 0` to fill the
/// prompt cache for the next turn: no tokens are written, and the next turn
/// finds its prompt cached.
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_only_request_fills_the_cache_for_the_next_turn() {
    let Some(served) = Served::any(Some(false)).await else { return };
    let app = &served.app;
    let question =
        "Name three colors of the rainbow, in a sentence of about twenty words. ".repeat(8);
    let warm = json!({
        "messages": [{"role": "user", "content": question}],
        "n_predict": 0, "stream": false,
    });
    let (status, text) = call(app, Method::POST, CHAT, &[], Some(&warm)).await;
    assert_eq!(status, 200, "{text}");
    let warmed: Value = serde_json::from_str(&text).unwrap();
    println!("RES prompt only: {warmed}");
    assert_eq!(warmed["choices"][0]["message"]["content"], "");
    assert_eq!(warmed["choices"][0]["finish_reason"], "length");
    assert_eq!(warmed["usage"]["completion_tokens"], 0);
    let prompt = warmed["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt > 100, "{warmed}");

    let next = json!({
        "model": "q",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 8, "temperature": 0, "stream": false,
    });
    let (status, text) = call(app, Method::POST, CHAT, &[], Some(&next)).await;
    assert_eq!(status, 200, "{text}");
    let reply: Value = serde_json::from_str(&text).unwrap();
    let cached = reply["timings"]["cache_n"].as_u64().unwrap();
    println!("RES the next turn found {cached} of {prompt} prompt tokens in the cache");
    assert!(cached * 2 > prompt, "the prompt was cached: {reply}");
}

/// The thresholds of the loop guard are a request's: a run of one token ends
/// an answer at the run the request names, and not at all with 0. A model that
/// does not write such a run for the prompt leaves nothing to end; then the
/// test says so.
#[tokio::test(flavor = "multi_thread")]
async fn the_thresholds_of_the_loop_guard_reach_a_real_reply() {
    let Some(served) = Served::any(Some(false)).await else { return };
    let app = &served.app;
    let ask = |extra: Value| {
        let mut body = json!({
            "model": "q",
            "messages": [{"role": "user", "content":
                "Write the letter a again and again, without spaces, 400 times."}],
            "temperature": 0, "max_tokens": 120, "stream": false,
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    let run = async |extra: Value| {
        let (status, text) = call(app, Method::POST, CHAT, &[], Some(&ask(extra))).await;
        assert_eq!(status, 200, "{text}");
        let reply: Value = serde_json::from_str(&text).unwrap();
        (
            reply["usage"]["completion_tokens"].as_u64().unwrap(),
            reply["choices"][0]["finish_reason"].as_str().unwrap().to_owned(),
        )
    };
    let (open, finish) = run(json!({"repeat_run_tokens": 0})).await;
    println!("RES no guard: {open} tokens, {finish}");
    let (cut, finish_cut) = run(json!({"repeat_run_tokens": 6})).await;
    println!("RES a run of 6 ends it: {cut} tokens, {finish_cut}");
    assert!(cut <= open, "a guard never makes a reply longer");
    if cut < open {
        assert_eq!(finish_cut, "length", "a run cut ends as a limit does");
        assert!(cut <= 6 + 6 + 60, "{cut} tokens");
    } else {
        println!("RES this model wrote no run of 6 equal tokens: nothing was cut");
    }
    // The values the guard cannot take are the request's mistake, and a 400.
    let (status, text) =
        call(app, Method::POST, CHAT, &[], Some(&ask(json!({"repeat_run_tokens": -1})))).await;
    assert_eq!(status, 400, "{text}");
    // The thinking's fields are for a model that thinks: this template switched it off
    // and still declares it, so they are read.
    let (status, text) = call(
        app,
        Method::POST,
        CHAT,
        &[],
        Some(&ask(json!({"reasoning_loop_tokens": 64, "reasoning_loop_period": 8,
                         "reasoning_loop_passages": 0.5}))),
    )
    .await;
    assert_eq!(status, 200, "{text}");
}

fn data_url(text: &str) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::from("data:text/plain;base64,");
    for chunk in text.as_bytes().chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, b)| n | u32::from(*b) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

/// A text document is read by the model on the three routes: the fact that only
/// the document holds comes back in the answer.
#[tokio::test(flavor = "multi_thread")]
async fn the_model_reads_a_text_document_on_every_route() {
    let Some(served) = Served::any(Some(false)).await else { return };
    let app = &served.app;
    let document = "Notes of the harbour office.\nThe berth code of the ship Marlin is 7342.\n\
                    The pilot on duty is called Ottilie.\n";
    let question = "What is the berth code of the ship Marlin? Answer with the number only.";
    let url = data_url(document);

    // chat
    let body = json!({"model": "q", "temperature": 0, "max_tokens": 60, "messages": [{
        "role": "user", "content": [
            {"type": "file", "file": {"filename": "notes.txt", "file_data": url}},
            {"type": "text", "text": question}]}]});
    let (status, text) = call(app, Method::POST, CHAT, &[], Some(&body)).await;
    assert_eq!(status, 200, "{text}");
    let reply: Value = serde_json::from_str(&text).unwrap();
    let said = reply["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
    println!("RES chat: {said:?}, prompt {} tokens", reply["usage"]["prompt_tokens"]);
    if gpu::synthetic() {
        assert!(!said.is_empty(), "{reply}");
        assert!(reply["usage"]["prompt_tokens"].as_u64().unwrap() > 100, "{reply}");
    } else {
        assert!(said.contains("7342"), "{reply}");
    }

    // Messages
    let body = json!({"model": "q", "temperature": 0, "max_tokens": 60, "messages": [{
        "role": "user", "content": [
            {"type": "document", "title": "notes.txt",
             "source": {"type": "text", "media_type": "text/plain", "data": document}},
            {"type": "text", "text": question}]}]});
    let (status, text) = call(app, Method::POST, "/v1/messages", &[], Some(&body)).await;
    assert_eq!(status, 200, "{text}");
    let reply: Value = serde_json::from_str(&text).unwrap();
    let said: String = reply["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|block| block["text"].as_str())
        .collect();
    println!("RES messages: {said:?}");
    if gpu::synthetic() {
        assert!(!said.is_empty(), "{reply}");
    } else {
        assert!(said.contains("7342"), "{reply}");
    }

    // Responses
    let body = json!({"model": "q", "temperature": 0, "max_output_tokens": 60, "input": [{
        "role": "user", "content": [
            {"type": "input_file", "filename": "notes.txt", "file_data": url},
            {"type": "input_text", "text": question}]}]});
    let (status, text) = call(app, Method::POST, "/v1/responses", &[], Some(&body)).await;
    assert_eq!(status, 200, "{text}");
    let reply: Value = serde_json::from_str(&text).unwrap();
    let said: String = reply["output"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|item| item["content"].as_array().cloned().unwrap_or_default())
        .filter_map(|part| part["text"].as_str().map(str::to_owned))
        .collect();
    println!("RES responses: {said:?}");
    if gpu::synthetic() {
        assert!(!said.is_empty(), "{reply}");
    } else {
        assert!(said.contains("7342"), "{reply}");
    }

    // The same document counts the same prompt on the route that counts.
    let count = json!({"model": "q", "messages": [{"role": "user", "content": [
        {"type": "file", "file": {"filename": "notes.txt", "file_data": url}},
        {"type": "text", "text": question}]}]});
    let (status, text) =
        call(app, Method::POST, "/v1/chat/completions/input_tokens", &[], Some(&count)).await;
    assert_eq!(status, 200, "{text}");
}
