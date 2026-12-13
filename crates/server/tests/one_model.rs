//! Which model a request gets: one rule on every route. With one model served, a missing, empty
//! or unknown name is that model (a harness may call the model by a name of its own, #284); with
//! several, a missing name is a 400 that lists the ids and a name no model has stays a 404. Every
//! route that takes a model has its own case here, in-process against a scripted engine.

mod common;

use std::sync::Arc;

use ares_api::{
    Answer, DecisionOutcome, DecisionRequest, DecisionResult, FinishReason, ModelCard, Usage,
};
use axum::Router;
use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

/// A route and the body it takes with a `model` left out.
struct Route {
    name: &'static str,
    path: &'static str,
    body: Value,
}

fn routes() -> Vec<Route> {
    let chat = json!([{"role": "user", "content": "hi"}]);
    vec![
        Route {
            name: "chat",
            path: "/v1/chat/completions",
            body: json!({"messages": chat, "max_tokens": 8}),
        },
        Route {
            name: "chat input tokens",
            path: "/v1/chat/completions/input_tokens",
            body: json!({"messages": chat}),
        },
        Route {
            name: "completions",
            path: "/v1/completions",
            body: json!({"prompt": "Once upon", "max_tokens": 8}),
        },
        Route {
            name: "responses",
            path: "/v1/responses",
            body: json!({"input": "hi", "max_output_tokens": 8}),
        },
        Route {
            name: "responses input tokens",
            path: "/v1/responses/input_tokens",
            body: json!({"input": "hi"}),
        },
        Route {
            name: "messages",
            path: "/v1/messages",
            body: json!({"messages": chat, "max_tokens": 8}),
        },
        Route {
            name: "count tokens",
            path: "/v1/messages/count_tokens",
            body: json!({"messages": chat}),
        },
        Route {
            name: "decisions",
            path: "/v1/systemone",
            body: json!({
                "state": "A message.",
                "questions": {"q": {"type": "choice", "criteria": {"a": null, "b": null}}},
            }),
        },
    ]
}

fn decide(request: &DecisionRequest) -> DecisionOutcome {
    let answers = request
        .questions
        .iter()
        .map(|question| {
            let logits: Vec<f32> = (0..question.n_options()).map(|i| -(i as f32)).collect();
            question.answer(&logits).unwrap()
        })
        .collect::<Vec<Answer>>();
    let usage = Usage { prompt_tokens: 3, completion_tokens: 1, ..Usage::default() };
    DecisionOutcome::Decided(DecisionResult { answers, usage, prefix_tokens: 0 })
}

/// An engine that serves the models `ids` and answers every kind of request.
fn engine(ids: &[&str]) -> Arc<MockEngine> {
    let cards = ids
        .iter()
        .map(|id| ModelCard { id: (*id).into(), context_length: 4096, created: 1_700_000_000 })
        .collect();
    let reply = vec![text("ok"), Step::DoneCounted { finish: FinishReason::Stop, completion: 1 }];
    MockEngine::with_models(
        cards,
        Plan::Script(reply),
        DecisionPlan::Script(vec![deliver_with(decide)]),
    )
    .qwen()
}

async fn serve(ids: &[&str]) -> (Arc<MockEngine>, Router) {
    let engine = engine(ids);
    let app = app(&engine).await;
    (engine, app)
}

fn with_model(route: &Route, model: Value) -> String {
    let mut body = route.body.clone();
    body["model"] = model;
    body.to_string()
}

#[tokio::test]
async fn with_one_model_a_request_without_a_name_is_that_model_on_every_route() {
    for route in routes() {
        let (engine, app) = serve(&["mock"]).await;
        for (how, body) in [
            ("no model", route.body.to_string()),
            ("model null", with_model(&route, Value::Null)),
            ("model empty", with_model(&route, json!(""))),
            ("model named", with_model(&route, json!("mock"))),
            ("model named otherwise", with_model(&route, json!("Qwen3.8-27B Ares"))),
        ] {
            let response = post(&app, route.path, &body).await;
            let status = response.status();
            let text = body_text(response).await;
            assert_eq!(status, StatusCode::OK, "{}, {how}: {text}", route.name);
            // The reply says the model by its id.
            if route.path != "/v1/messages/count_tokens" && !route.path.ends_with("input_tokens") {
                assert!(text.contains("\"mock\""), "{}, {how}: {text}", route.name);
            }
        }
        // The engine got the model's id each time, whatever the request said.
        let generated: Vec<String> = engine.submitted().into_iter().map(|r| r.model).collect();
        let decided: Vec<String> = engine.decided().into_iter().map(|r| r.model).collect();
        assert!(
            generated.iter().chain(&decided).all(|model| model == "mock"),
            "{}: {generated:?} {decided:?}",
            route.name
        );
    }
}

#[tokio::test]
async fn with_several_models_a_request_without_a_name_is_a_400_that_lists_the_ids() {
    for route in routes() {
        let (engine, app) = serve(&["mock", "mock-2"]).await;
        for (how, body) in
            [("no model", route.body.to_string()), ("model empty", with_model(&route, json!("")))]
        {
            let response = post(&app, route.path, &body).await;
            let status = response.status();
            let text = body_text(response).await;
            // The decisions route answers in the shape of Flide's API: a 422 with `detail`.
            let refused = if route.path == "/v1/systemone" {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::BAD_REQUEST
            };
            assert_eq!(status, refused, "{}, {how}: {text}", route.name);
            assert!(
                text.contains("mock, mock-2"),
                "{}, {how}: the ids are listed: {text}",
                route.name
            );
        }
        assert!(engine.submitted().is_empty() && engine.decided().is_empty(), "{}", route.name);
        // A name picks the model (the scripted engine counts tokens for `mock` only).
        let body = with_model(&route, json!("mock"));
        let status = post(&app, route.path, &body).await.status();
        assert_eq!(status, StatusCode::OK, "{}", route.name);
    }
}

#[tokio::test]
async fn a_name_no_model_has_is_a_404_only_when_several_models_are_served() {
    for route in routes() {
        // One model: whatever the request calls it, that model answers, and the engine is asked
        // under the model's id.
        let (engine, app) = serve(&["mock"]).await;
        let response = post(&app, route.path, &with_model(&route, json!("nope"))).await;
        let status = response.status();
        let text = body_text(response).await;
        assert_eq!(status, StatusCode::OK, "{}: {text}", route.name);
        let generated: Vec<String> = engine.submitted().into_iter().map(|r| r.model).collect();
        let decided: Vec<String> = engine.decided().into_iter().map(|r| r.model).collect();
        assert!(
            generated.iter().chain(&decided).all(|model| model == "mock"),
            "{}: {generated:?} {decided:?}",
            route.name
        );
        // Several: nobody has the name, and nothing is asked of an engine.
        let (engine, app) = serve(&["mock", "mock-2"]).await;
        let response = post(&app, route.path, &with_model(&route, json!("nope"))).await;
        let status = response.status();
        let text = body_text(response).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{}: {text}", route.name);
        assert!(text.contains("nope"), "{}: {text}", route.name);
        assert!(engine.submitted().is_empty() && engine.decided().is_empty(), "{}", route.name);
    }
}

#[tokio::test]
async fn the_routes_that_read_the_model_from_the_query_follow_the_same_rule() {
    let (_, app) = serve(&["mock"]).await;
    for path in ["/props", "/slots", "/props?model=", "/slots?model=mock"] {
        let status = get(&app, path).await.status();
        assert_eq!(status, StatusCode::OK, "{path}");
    }
    // The scripted engine has no metrics: 501 is the answer of the model, so the name was taken.
    assert_eq!(get(&app, "/metrics").await.status(), StatusCode::NOT_IMPLEMENTED);
    // A name the one model does not have is the one model, here too, and what is said of it
    // is said of the model by its id.
    let (status, props) = json(get(&app, "/props?model=nope").await).await;
    assert_eq!(status, StatusCode::OK, "{props}");
    assert_eq!(
        (props["model"].as_str(), props["model_alias"].as_str(), props["role"].as_str()),
        (Some("mock"), Some("mock"), Some("model")),
        "{props}"
    );
    assert_eq!(get(&app, "/slots?model=nope").await.status(), StatusCode::OK);
    assert_eq!(get(&app, "/metrics?model=nope").await.status(), StatusCode::NOT_IMPLEMENTED);
    let (_, app) = serve(&["mock", "mock-2"]).await;
    // The server's own properties, not a model's, for a router.
    assert_eq!(get(&app, "/props").await.status(), StatusCode::OK);
    for path in ["/slots", "/metrics", "/slots?model="] {
        let response = get(&app, path).await;
        let status = response.status();
        let text = body_text(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {text}");
        assert!(text.contains("mock, mock-2"), "{path}: {text}");
    }
    assert_eq!(get(&app, "/slots?model=mock-2").await.status(), StatusCode::OK);
    assert_eq!(get(&app, "/metrics?model=mock-2").await.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(get(&app, "/slots?model=nope").await.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn tokenize_and_detokenize_follow_the_same_rule() {
    let (_, app) = serve(&["mock", "mock-2"]).await;
    for (path, body) in [
        ("/tokenize", json!({"content": "hi"})),
        ("/tokenize", json!({"content": "hi", "model": ""})),
        ("/tokenize", json!({"messages": [{"role": "user", "content": "hi"}]})),
        ("/tokenize", json!({"messages": [{"role": "user", "content": "hi"}], "model": ""})),
        ("/tokenize", json!({"messages": [{"role": "user", "content": "hi"}], "model": null})),
        ("/detokenize", json!({"tokens": [1, 2]})),
        ("/detokenize", json!({"tokens": [1, 2], "model": ""})),
    ] {
        let response = post(&app, path, &body.to_string()).await;
        let status = response.status();
        let text = body_text(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}: {text}");
        assert!(text.contains("mock, mock-2"), "{path} {body}: {text}");
    }
    let named = json!({"content": "hi", "model": "nope"});
    assert_eq!(post(&app, "/tokenize", &named.to_string()).await.status(), StatusCode::NOT_FOUND);
    // One model: the name is the one model's, and the answer is the scripted engine's (it does
    // not tokenize).
    let (_, app) = serve(&["mock"]).await;
    assert_eq!(
        post(&app, "/tokenize", &named.to_string()).await.status(),
        StatusCode::NOT_IMPLEMENTED
    );
}

#[tokio::test]
async fn a_control_without_a_name_goes_to_the_one_model() {
    let (_, app) = serve(&["mock"]).await;
    let control = json!({"id": "chatcmpl-1", "action": "reasoning_end"}).to_string();
    // The scripted engine cannot end a thinking: 501 is the answer of the model, so the one model
    // was taken for the missing name.
    let (status, body) = json(post(&app, "/v1/chat/completions/control", &control).await).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    let (_, app) = serve(&["mock", "mock-2"]).await;
    let status = post(&app, "/v1/chat/completions/control", &control).await.status();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}
