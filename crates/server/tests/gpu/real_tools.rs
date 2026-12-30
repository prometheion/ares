//! Tool calls through the server, with the synthetic served `qwen35` model on
//! a GPU and with the 27B on two: the template's tools reach the model, a
//! required call and a named function come back as valid calls, `auto` calls
//! when the question needs the tool and the reply is the same streamed, a
//! history with calls and results is answered, a call the model opens inside
//! its thinking is a call, and the reply with drafts is the reply without,
//! also where the 27B thinks before it calls and takes the drafts of its MTP
//! block. Lines that start with `RES` say what the models did.
//!
//! The server runs in this process over the real engine (requests go through
//! the router without a socket). Needs `ARES_TEST_CUDA=1`; `ARES_TEST_DEVICE`
//! names the device (default 0). The synthetic model needs no file; real-model
//! quality assertions run with `ARES_TEST_API_MODEL` (Qwen3.8-27B,
//! Qwen4-35B-A3B or Qwen3.8-Flash-Next, loaded as `ares --model` loads it: see
//! `gpu/gpu.rs`). The tests on the 27B with its drafts need
//! `ARES_TEST_QWEN38_27B` (Qwen3.8-27B-UD-Q4_K_S.gguf) and two GPUs.
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_QWEN38_27B=Qwen3.8-27B-UD-Q4_K_S.gguf \
//!     cargo test --release -p ares-server --test gpu real_tools -- --test-threads=1 --nocapture
//! ```

use std::path::PathBuf;

use ares_api::{Event, FinishReason, Usage};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";

/// The server over the engine.
struct Served(crate::gpu::Served);

impl std::ops::Deref for Served {
    type Target = crate::gpu::Served;

    fn deref(&self) -> &crate::gpu::Served {
        &self.0
    }
}

impl Served {
    /// The model of `ARES_TEST_API_MODEL` if one is named, else the synthetic
    /// small model; `None` (and a note) when neither is.
    async fn any() -> Option<Self> {
        crate::gpu::Served::any(None).await.map(Self)
    }

    /// The 27B over both cards with its MTP block and the n-gram drafter
    /// (`crate::gpu::large_model`): the prompt with the tools and the replies of the
    /// test fit in its 1024 tokens.
    async fn start_drafting(path: PathBuf) -> Self {
        let (runtime, _) = crate::gpu::large_model(&path, None);
        Self(crate::gpu::Served::over(runtime, path).await)
    }

    /// Checks that two replies to the same request are the same reply, where
    /// they must be (`crate::gpu::must_agree`); the caller checks each on its
    /// own.
    fn agree(&self, reply: &Reply, other: &Reply, what: &str) {
        if crate::gpu::must_agree(self.repeatable, &reply.hash, &other.hash, what) {
            assert_eq!(reply, other, "{what}");
        }
    }

    async fn post(&self, body: &Value) -> (u16, String) {
        self.0.ask(CHAT, body).await
    }

    /// A chat request with the tools of these tests, as the model served here
    /// needs it.
    fn request(&self, question: &str, extra: Value) -> Value {
        request(self.synthetic(), question, extra)
    }

    /// The reply to a request that is to succeed.
    async fn ask(&self, body: &Value) -> Reply {
        self.ask_timed(body).await.0
    }

    /// The drafts of the model's MTP block that the engine has verified
    /// and accepted so far, and those of the n-gram drafter.
    fn drafts(&self) -> [(u64, u64); 2] {
        let runtime = self.runtime.as_ref().expect("a runtime built here");
        let counters = runtime.snapshot().expect("the conductor answers").counters;
        [1, 0].map(|source| {
            let verified: u64 = counters.draft_lengths[source]
                .iter()
                .enumerate()
                .map(|(drafts, windows)| drafts as u64 * windows)
                .sum();
            (verified, counters.drafts_accepted_at[source].iter().sum())
        })
    }

    /// The reply to a request that is to succeed, and the timings the server
    /// reports with it.
    async fn ask_timed(&self, body: &Value) -> (Reply, Value) {
        let (status, text) = self.post(body).await;
        assert_eq!(status, 200, "{text}");
        let answer: Value = serde_json::from_str(&text).unwrap();
        let choice = &answer["choices"][0];
        let message = &choice["message"];
        let calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
        let reply = Reply {
            content: message["content"].as_str().unwrap().to_owned(),
            reasoning: message["reasoning_content"].as_str().unwrap_or_default().to_owned(),
            calls: calls
                .iter()
                .map(|call| {
                    let function = &call["function"];
                    (
                        function["name"].as_str().unwrap().to_owned(),
                        function["arguments"].as_str().unwrap().to_owned(),
                    )
                })
                .collect(),
            finish: choice["finish_reason"].as_str().unwrap().to_owned(),
            hash: answer["timings"]["token_hash"].as_str().unwrap_or_default().to_owned(),
        };
        (reply, answer["timings"].clone())
    }

    /// The same request streamed, with the deltas put together.
    async fn stream(&self, body: &Value) -> Reply {
        let mut body = body.clone();
        body["stream"] = json!(true);
        let (status, text) = self.post(&body).await;
        assert_eq!(status, 200, "{text}");
        let mut reply = Reply::default();
        for event in text.split("\n\n") {
            let Some(data) = event.lines().find_map(|line| line.strip_prefix("data: ")) else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            let choice = &chunk["choices"][0];
            let delta = &choice["delta"];
            let content = delta["content"].as_str().unwrap_or_default();
            assert!(!content.contains("tool_call>"), "markup in a content delta: {content:?}");
            reply.content.push_str(content);
            reply.reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = call["index"].as_u64().unwrap() as usize;
                if let Some(name) = call["function"]["name"].as_str() {
                    assert_eq!(index, reply.calls.len(), "the name comes first: {call}");
                    assert!(call["id"].is_string() && call["type"] == "function", "{call}");
                    reply.calls.push((name.to_owned(), String::new()));
                }
                reply.calls[index].1.push_str(call["function"]["arguments"].as_str().unwrap());
            }
            if let Some(finish) = choice["finish_reason"].as_str() {
                reply.finish = finish.to_owned();
                reply.hash = chunk["timings"]["token_hash"].as_str().unwrap_or_default().to_owned();
            }
        }
        reply
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
struct Reply {
    content: String,
    reasoning: String,
    /// Each call: its name and its arguments as the text that came.
    calls: Vec<(String, String)>,
    finish: String,
    /// The hash of the reply's tokens.
    hash: String,
}

fn tools(synthetic: bool) -> Value {
    let mut tools = json!([
        {"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The name of the city"},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "days"],
            },
        }},
        {"type": "function", "function": {
            "name": "get_time",
            "description": "Get the current time.",
            "parameters": {"type": "object", "properties": {}},
        }},
    ]);
    if synthetic {
        // A bound on the free string lets the grammar close the argument; the
        // synthetic model writes one letter again and again. `unit` stays
        // optional, so the call grammar's optional arguments are exercised.
        tools[0]["function"]["parameters"]["properties"]["city"]["maxLength"] = json!(12);
        tools[0]["function"]["parameters"]["properties"]["city"]["pattern"] = json!("^[a-z]+$");
    }
    tools
}

fn request(synthetic: bool, question: &str, extra: Value) -> Value {
    let mut body = json!({
        "model": "q",
        "messages": [{"role": "user", "content": question}],
        "tools": tools(synthetic),
        "max_tokens": 400,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if synthetic {
        // The synthetic model writes printable letters when the grammar leaves
        // a choice: after the required arguments it would repeat the optional
        // `unit` forever instead of closing the call. A bias on `/` makes the
        // closing tag (`</function>`) win over another `parameter=` (`p`).
        // The number is that of `/` in the synthetic vocabulary alone: in the
        // 27B's it is `P`, which that model then writes and nothing else.
        body["logit_bias"] = json!([[47, 1000.0]]);
        body["parallel_tool_calls"] = json!(false);
    }
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

/// The calls are of the tools of the request, with whole JSON arguments of
/// their schema.
fn check(reply: &Reply) {
    assert!(!reply.content.contains("tool_call>"), "markup in the content: {reply:?}");
    for (name, arguments) in &reply.calls {
        let arguments: Value = serde_json::from_str(arguments)
            .unwrap_or_else(|e| panic!("the arguments are not JSON ({e}): {arguments}"));
        let arguments = arguments.as_object().expect("an object");
        match name.as_str() {
            "get_time" => assert!(arguments.is_empty(), "{arguments:?}"),
            "get_weather" => {
                assert!(arguments["city"].is_string(), "{arguments:?}");
                let days = arguments["days"].as_i64().expect("an integer");
                assert!((1..=7).contains(&days), "{days}");
                if let Some(unit) = arguments.get("unit") {
                    assert!(unit == "celsius" || unit == "fahrenheit", "{unit}");
                }
                assert!(arguments.keys().all(|k| ["city", "days", "unit"].contains(&k.as_str())));
            }
            other => panic!("a tool nobody offered: {other}"),
        }
    }
}

const WEATHER: &str = "What will the weather be in Paris over the next 3 days?";

#[tokio::test(flavor = "multi_thread")]
async fn the_template_of_the_model_declares_the_tagged_calls() {
    let Some(served) = Served::any().await else { return };
    let format = served.engine.chat_format("q").expect("a chat format");
    let tools = format.tools.expect("a format for calls");
    assert_eq!(tools.trigger(), "<tool_call>");
    assert_eq!(tools.param_close, "\n</parameter>\n");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_that_is_required_or_named_is_a_valid_call() {
    let Some(served) = Served::any().await else { return };
    for (what, mut extra) in [
        ("required", json!({"tool_choice": "required"})),
        ("required, one call", json!({"tool_choice": "required", "parallel_tool_calls": false})),
        (
            "named",
            json!({"tool_choice": {"type": "function", "function": {"name": "get_time"}},
                   "parallel_tool_calls": false}),
        ),
        (
            "required, thinking",
            json!({"tool_choice": "required", "chat_template_kwargs": {"enable_thinking": true},
                   "max_tokens": 1500}),
        ),
        ("required, sampled", json!({"tool_choice": "required", "temperature": 0.8, "seed": 3})),
    ] {
        if served.synthetic() && what.contains("thinking") {
            extra["reasoning_budget_tokens"] = json!(16);
        }
        let reply = served.ask(&served.request(WEATHER, extra)).await;
        println!("RES {what}: {reply:?}");
        assert_eq!(reply.finish, "tool_calls", "{what}: {reply:?}");
        assert!(!reply.calls.is_empty(), "{what}");
        check(&reply);
        assert_eq!(reply.content, "", "{what}: a required call has no text before it");
        if what.contains("one call") || what == "named" {
            assert_eq!(reply.calls.len(), 1, "{what}");
        }
        if what == "named" {
            assert_eq!(reply.calls[0].0, "get_time");
        }
        if what.contains("thinking") {
            assert!(!reply.reasoning.is_empty(), "the reasoning is free and comes back");
        }
    }
}

/// A string argument follows the `pattern`, the `format` and the lengths of
/// its schema, which the grammar of calls writes for the raw text of a value.
#[tokio::test(flavor = "multi_thread")]
async fn a_string_argument_follows_the_rules_of_its_schema() {
    let Some(served) = Served::any().await else { return };
    let tools = json!([{"type": "function", "function": {
        "name": "book_flight",
        "description": "Book a flight.",
        "parameters": {
            "type": "object",
            "properties": {
                "from": {"type": "string", "pattern": "^[A-Z]{3}$",
                         "description": "The IATA code of the airport"},
                "date": {"type": "string", "format": "date"},
                "passenger": {"type": "string", "minLength": 2, "maxLength": 12},
            },
            "required": ["from", "date", "passenger"],
        },
    }}]);
    let body = json!({
        "model": "q",
        "messages": [{"role": "user",
                      "content": "Book a flight for Anna from Paris on the 3rd of March 2027."}],
        "tools": tools,
        "tool_choice": "required",
        "parallel_tool_calls": false,
        "max_tokens": 200,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let reply = served.ask(&body).await;
    println!("RES string rules: {reply:?}");
    assert_eq!(reply.finish, "tool_calls", "{reply:?}");
    let arguments: Value = serde_json::from_str(&reply.calls[0].1).unwrap();
    let from = arguments["from"].as_str().expect("a string");
    assert!(from.len() == 3 && from.chars().all(|c| c.is_ascii_uppercase()), "{arguments}");
    let date = arguments["date"].as_str().expect("a string").as_bytes();
    let digits = date.iter().filter(|b| b.is_ascii_digit()).count();
    assert!(date.len() == 10 && date[4] == b'-' && date[7] == b'-' && digits == 8, "{arguments}");
    let passenger = arguments["passenger"].as_str().expect("a string");
    assert!((2..=12).contains(&passenger.chars().count()), "{arguments}");
}

#[tokio::test(flavor = "multi_thread")]
async fn with_auto_the_model_calls_or_answers_and_a_stream_is_the_same_reply() {
    let Some(served) = Served::any().await else { return };
    let mut called = 0;
    for question in [
        WEATHER,
        "Say hello in German.",
        "What time is it, and how is the weather in Rome tomorrow?",
    ] {
        let body = served.request(question, json!({}));
        let reply = served.ask(&body).await;
        println!("RES auto {question:?}: {reply:?}");
        check(&reply);
        let expected = if !reply.calls.is_empty() {
            "tool_calls"
        } else if served.synthetic() {
            "length"
        } else {
            "stop"
        };
        assert_eq!(reply.finish, expected, "{reply:?}");
        called += usize::from(!reply.calls.is_empty());
        let streamed = served.stream(&body).await;
        check(&streamed);
        served.agree(&streamed, &reply, "the stream is the whole reply");
    }
    println!("RES auto: {called} of 3 questions were answered with calls");
    if !served.synthetic() {
        assert!(called >= 1, "the model never called a tool it was offered for the weather");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn with_none_the_reply_is_text() {
    let Some(served) = Served::any().await else { return };
    let reply = served.ask(&served.request(WEATHER, json!({"tool_choice": "none"}))).await;
    println!("RES none: {reply:?}");
    assert!(reply.calls.is_empty() && reply.finish != "tool_calls", "{reply:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_history_with_calls_and_results_is_answered() {
    let Some(served) = Served::any().await else { return };
    let first = served.ask(&served.request(WEATHER, json!({"tool_choice": "required"}))).await;
    check(&first);
    let calls: Vec<Value> = first
        .calls
        .iter()
        .enumerate()
        .map(|(i, (name, arguments))| {
            json!({"id": format!("call_{i}"), "type": "function",
                   "function": {"name": name, "arguments": arguments}})
        })
        .collect();
    let mut messages = vec![
        json!({"role": "user", "content": WEATHER}),
        json!({"role": "assistant", "content": first.content, "tool_calls": calls}),
    ];
    for i in 0..first.calls.len() {
        messages.push(json!({"role": "tool", "tool_call_id": format!("call_{i}"),
                             "content": "Sunny, 21 degrees on all three days."}));
    }
    let reply = served.ask(&served.request(WEATHER, json!({"messages": messages}))).await;
    println!("RES after the results: {reply:?}");
    check(&reply);
    assert!(!reply.content.is_empty() || !reply.calls.is_empty(), "{reply:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_the_limit_cuts_ends_with_length_and_no_markup() {
    let Some(served) = Served::any().await else { return };
    for limit in [3, 8, 14, 20] {
        let body = served.request(WEATHER, json!({"tool_choice": "required", "max_tokens": limit}));
        let reply = served.ask(&body).await;
        println!("RES cut at {limit}: {reply:?}");
        assert!(!reply.content.contains('<'), "{reply:?}");
        if reply.finish == "length" {
            assert!(reply.calls.len() <= 1, "{reply:?}");
        }
        let streamed = served.stream(&body).await;
        assert!(!streamed.content.contains('<'), "{streamed:?}");
        if streamed.finish == "length" {
            assert!(streamed.calls.len() <= 1, "{streamed:?}");
        }
        served.agree(&streamed, &reply, &format!("cut at {limit}"));
    }
}

/// The tools of the test of a call inside the thinking: no argument of them
/// is free text. The text of a string may be anything up to its closing tag,
/// the marker of a call included, and the bias that test puts on the marker
/// would write the marker there.
fn tools_without_text() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "enum": ["Paris", "Rome", "Berlin"]},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7},
                },
                "required": ["city", "days"],
            },
        }},
        {"type": "function", "function": {
            "name": "get_time",
            "description": "Get the current time.",
            "parameters": {"type": "object", "properties": {}},
        }},
    ])
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_the_model_opens_inside_its_thinking_is_a_call() {
    let Some(served) = Served::any().await else { return };
    // The model thinks, and the tag that closes its thinking is banned: a
    // call it makes it has to open inside the thinking. The tag and the
    // marker are the template's.
    //
    // Whether a model does that is the model's business: the synthetic model
    // under the ban alone writes one letter on to any limit and never writes
    // the marker. So the
    // marker's token gets a bias, the least of a ladder with which the reply
    // has a call. With the first steps the model thinks before it calls; the
    // last is more than any logit is apart from another, and the marker is
    // the first token of such a reply whatever the model would have written.
    // One call is allowed, because the bias would open another after every
    // call.
    let format = served.engine.chat_format("q").expect("a chat format");
    let thinking = format.thinking.expect("the model thinks");
    let close = thinking.end_tag().to_owned();
    // How the prompt opens the thinking: `<think>\n` for Qwen3.x, `<think>` for Qwen4.
    let opened = thinking.prompt_on.clone();
    let marker = format.tools.expect("a format for calls").trigger().to_owned();
    let tokenizer =
        ares_tokenizer::Tokenizer::from_gguf(&ares_gguf::Gguf::open(&served.path).unwrap())
            .unwrap();
    let options = ares_tokenizer::EncodeOptions { add_special: false, parse_special: true };
    let closing = tokenizer.encode(&close, options);
    assert_eq!(closing.len(), 1, "{close} is {closing:?}");
    let opening = tokenizer.encode(&marker, options);
    assert_eq!(opening.len(), 1, "{marker} is {opening:?}");
    let pinned = |extra: Value, bias: Option<f64>| {
        let mut body = served.request(WEATHER, extra);
        body["tools"] = tools_without_text();
        body["parallel_tool_calls"] = json!(false);
        body["chat_template_kwargs"] = json!({"enable_thinking": true});
        body["logit_bias"] = match bias {
            Some(bias) => json!([[closing[0], false], [opening[0], bias]]),
            None => json!([[closing[0], false]]),
        };
        body["max_tokens"] = json!(300);
        body
    };
    const LADDER: [f64; 10] = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 28.0, 1000.0];

    let named = json!({"type": "function", "function": {"name": "get_weather"}});
    let mut thought = 0;
    for (what, extra) in [
        ("required", json!({"tool_choice": "required"})),
        ("named", json!({"tool_choice": named})),
        ("required, sampled", json!({"tool_choice": "required", "temperature": 0.8, "seed": 3})),
        ("auto", json!({})),
    ] {
        let mut found = None;
        for bias in LADDER {
            let body = pinned(extra.clone(), Some(bias));
            let reply = served.ask(&body).await;
            println!("RES in the thinking, {what}, a bias of {bias} on the marker: {reply:?}");
            assert_eq!(reply.content, "", "{what}: {reply:?}");
            assert!(!reply.reasoning.contains(&marker), "{what}: the marker in the reasoning");
            if reply.finish != "tool_calls" {
                // The model thought to the limit (or into a call that the
                // limit cut), or, with auto, which may, ended its reply
                // thinking.
                let ended = what == "auto" && reply.finish == "stop" && reply.calls.is_empty();
                assert!(reply.finish == "length" || ended, "{what}: {reply:?}");
                continue;
            }
            check(&reply);
            found = Some((body, reply));
            break;
        }
        let (body, reply) = found.expect("the marker comes with the last bias of the ladder");
        // The same reply raw shows that the model never left its thinking:
        // the content is the thinking from the tag the prompt ended with on,
        // and has no closing tag (which the model could still spell out
        // with other tokens; then nothing was tested here).
        let mut raw = body.clone();
        raw["reasoning_format"] = json!("none");
        let raw = served.ask(&raw).await;
        assert!(raw.content.starts_with("<think>"), "{what}: {raw:?}");
        if crate::gpu::must_agree(served.repeatable, &raw.hash, &reply.hash, what) {
            assert!(
                !raw.content.contains(&close),
                "{what}: the model spelled the banned tag out, so no call was inside the thinking"
            );
            assert_eq!(raw.calls, reply.calls, "{what}: the raw reply has the same calls");
            // Nothing of the marker in the text, and no answer: the reasoning
            // up to the marker and the call after it are the whole reply.
            assert!(!raw.content.contains(&marker), "{what}: the marker in the content");
            let thought = format!("{opened}{}", reply.reasoning);
            assert_eq!(raw.content.trim_end(), thought.trim_end());
        }
        assert_eq!(reply.finish, "tool_calls", "{what}: {reply:?}");
        assert_eq!(reply.calls, [reply.calls[0].clone()], "{what}: one call");
        if what == "named" {
            assert_eq!(reply.calls[0].0, "get_weather");
        }
        thought += usize::from(!reply.reasoning.is_empty());
        let streamed = served.stream(&body).await;
        let without = {
            let mut plain = body.clone();
            plain["draft"] = json!(false);
            served.ask(&plain).await
        };
        // A call the limit cut is no whole call (another run of a model that
        // is not repeatable may be cut where this one was not).
        for other in [&streamed, &without] {
            if other.finish != "length" {
                check(other);
            }
        }
        served.agree(&streamed, &reply, &format!("{what}: the stream is the whole reply"));
        let same = format!("{what}: the tokens with drafts are those without");
        served.agree(&without, &reply, &same);
    }
    println!("RES in the thinking: {thought} of 4 replies thought before the call");
    if !served.synthetic() {
        assert!(
            thought > 0,
            "no reply thought before its call: the reasoning before one is not shown"
        );
    }

    // A reply that must call cannot end while it thinks, and one that never
    // writes the marker thinks to the limit: under the ban alone the reply is
    // reasoning, cut, with no call and no answer.
    let reply = served.ask(&pinned(json!({"tool_choice": "required"}), None)).await;
    println!("RES in the thinking, required, the ban alone: {reply:?}");
    if reply.calls.is_empty() {
        assert_eq!(reply.finish, "length", "{reply:?}");
        assert!(reply.content.is_empty() && !reply.reasoning.is_empty(), "{reply:?}");
    }

    // With none the same model under the same ban only thinks: whatever it
    // writes is reasoning, and there is no call.
    let body = pinned(json!({"tool_choice": "none"}), None);
    let reply = served.ask(&body).await;
    println!("RES in the thinking, none: {reply:?}");
    assert!(reply.calls.is_empty() && reply.finish != "tool_calls", "{reply:?}");
    assert_eq!(reply.content, "", "the thinking was never closed");
    let streamed = served.stream(&body).await;
    served.agree(&streamed, &reply, "none: the stream is the whole reply");
}

/// A test that builds a real model itself (the 27B below) sends it requests
/// with nothing of what the synthetic model needs, whatever the environment
/// names: a bias on a token's number means another token there.
#[tokio::test]
async fn a_request_to_a_model_a_test_built_carries_nothing_for_the_synthetic_one() {
    let engine = crate::common::MockEngine::script(vec![crate::common::Step::Send(Event::Done {
        finish: FinishReason::Stop,
        usage: Usage::default(),
    })])
    .qwen();
    let served = Served(crate::gpu::Served::over_engine(engine.clone(), PathBuf::new()).await);
    let mut body = served.request(WEATHER, json!({}));
    body["model"] = json!("mock");
    served.ask(&body).await;
    let submitted = engine.submitted();
    assert!(submitted[0].sampling.logit_bias.is_empty(), "{:?}", submitted[0].sampling);
    let city = &body["tools"][0]["function"]["parameters"]["properties"]["city"];
    assert!(city["pattern"].is_null() && city["maxLength"].is_null(), "{city}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_27b_calls_the_same_with_drafts_and_without() {
    let Some(path) = crate::gpu::large() else { return };
    let served = Served::start_drafting(path).await;
    // The replies of the first two are a call from their first token: the
    // rule binds all of them, and the drafts are the n-gram drafter's. The
    // others think first, which the rule leaves free (a required call too,
    // #142: its thinking rows carry only the ban of the end tokens): there the
    // request takes the drafts of the model's MTP block, up to the token that
    // makes the rule bind. Each of these asks something of its own: the n-gram
    // drafter keeps the text of the replies before, and where a reply repeats one
    // of them its drafts are taken for all of it and none of the block's.
    let thinking = |extra: Value| {
        let mut body =
            json!({"chat_template_kwargs": {"enable_thinking": true}, "max_tokens": 1500});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    for (what, question, extra) in [
        ("auto", WEATHER, json!({})),
        ("required", WEATHER, json!({"tool_choice": "required"})),
        ("auto, thinking", WEATHER, thinking(json!({}))),
        (
            "required, thinking",
            "Do I need an umbrella in Oslo during the coming five days?",
            thinking(json!({"tool_choice": "required"})),
        ),
        (
            "named, thinking",
            "I fly to Madrid tomorrow and stay for two days. Which clothes should I pack?",
            thinking(
                json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
            ),
        ),
    ] {
        let body = served.request(question, extra);
        let before = served.drafts();
        let (reply, timings) = served.ask_timed(&body).await;
        let after = served.drafts();
        println!("RES 27B {what}: {reply:?}");
        check(&reply);
        assert!(!reply.calls.is_empty(), "{what}: the 27B does not call the tool: {reply:?}");
        assert_eq!(reply.finish, "tool_calls", "{what}");
        let mut plain = body.clone();
        plain["draft"] = json!(false);
        let (without, plain_timings) = served.ask_timed(&plain).await;
        // What the engine counted for the request with drafts, and the speed
        // the server reports for the two: one run each, and the n-gram drafter has
        // the text of the replies before this one, so these are no benchmark.
        let [own, ngram] = [0, 1].map(|i| (after[i].0 - before[i].0, after[i].1 - before[i].1));
        println!(
            "RES 27B {what}: {} tokens; of the MTP block's drafts {} verified and {} accepted, \
             of the n-gram drafter's {} and {}; {} tokens/s with drafts, {} without",
            timings["predicted_n"],
            own.0,
            own.1,
            ngram.0,
            ngram.1,
            timings["predicted_per_second"],
            plain_timings["predicted_per_second"]
        );
        if what.contains("thinking") {
            assert!(!reply.reasoning.is_empty(), "{what}: the 27B did not think: {reply:?}");
            // The chain runs in the thinking whatever the rule is (#142); how
            // many of its drafts the model takes is its business.
            assert!(own.0 > 0, "{what}: no draft of the MTP block was verified in the thinking");
            if what == "auto, thinking" {
                assert!(own.1 > 0, "{what}: no draft of the MTP block was accepted");
            }
        }
        assert_eq!(without.hash, reply.hash, "{what}: the tokens with drafts are those without");
        assert_eq!(without, reply, "{what}");
        assert_eq!(served.stream(&body).await, reply, "{what}: the stream is the whole reply");
    }
}
