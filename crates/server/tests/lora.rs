//! llama.cpp's `/lora-adapters` route over the scripted engine: listing the adapters with
//! their current scales, setting the global scales, and refusing malformed requests.

mod common;

use ares_api::{FinishReason, LoraAdapter, LoraSelection};
use axum::http::StatusCode;
use common::*;
use serde_json::json;

fn adapters() -> Vec<LoraAdapter> {
    vec![
        LoraAdapter { id: 0, path: "/models/style.gguf".into(), scale: 1.0 },
        LoraAdapter { id: 1, path: "/models/code.gguf".into(), scale: 0.5 },
    ]
}

#[tokio::test]
async fn the_adapters_are_listed_and_their_global_scales_can_be_set() {
    let engine = MockEngine::script(vec![]);
    engine.set_loras(adapters());
    let app = app(&engine).await;

    let (status, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body,
        json!([
            {"id": 0, "path": "/models/style.gguf", "scale": 1.0},
            {"id": 1, "path": "/models/code.gguf", "scale": 0.5},
        ])
    );
    // The model may be named in the query.
    let (status, body) = json(get(&app, "/lora-adapters?model=mock").await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body.as_array().unwrap().len(), 2);

    let (status, body) = json(
        post(
            &app,
            "/lora-adapters",
            &json!([{"id": 0, "scale": 0.25}, {"id": 1, "scale": 2}]).to_string(),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({"success": true}));

    let (_, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(
        body,
        json!([
            {"id": 0, "path": "/models/style.gguf", "scale": 0.25},
            {"id": 1, "path": "/models/code.gguf", "scale": 2.0},
        ])
    );

    // Adapters the update leaves out are set to zero, as llama.cpp's route does:
    // naming adapter 1 alone turns adapter 0 off.
    let (status, body) =
        json(post(&app, "/lora-adapters", r#"[{"id":1,"scale":0.75}]"#).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(body[0]["scale"], 0.0, "adapter 0 is off");
    assert_eq!(body[1]["scale"], 0.75, "adapter 1 keeps its posted scale");

    // An empty update turns every adapter off and succeeds, as llama.cpp's route does.
    let (status, body) = json(post(&app, "/lora-adapters", "[]").await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!((body[0]["scale"].clone(), body[1]["scale"].clone()), (json!(0.0), json!(0.0)));

    // A repeated id takes its last scale; an adapter left out is off.
    let (status, _) =
        json(post(&app, "/lora-adapters", r#"[{"id":1,"scale":1},{"id":1,"scale":0.5}]"#).await)
            .await;
    assert_eq!(status, StatusCode::OK);
    let (_, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(body[0]["scale"], 0.0);
    assert_eq!(body[1]["scale"], 0.5);

    // A posted 0.1 is answered as 0.1, not as the f64 expansion of its f32 value.
    let (status, body) =
        json(post(&app, "/lora-adapters", r#"[{"id":0,"scale":0.1}]"#).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(body[0]["scale"], json!(0.1), "{body}");
}

#[tokio::test]
async fn a_server_without_adapters_lists_none_and_refuses_to_set_any() {
    let engine = MockEngine::script(vec![]);
    let app = app(&engine).await;
    let (status, body) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!([]));

    let (status, body) = json(post(&app, "/lora-adapters", "[]").await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({"success": true}));

    let (status, body) = json(post(&app, "/lora-adapters", r#"[{"id":0,"scale":1}]"#).await).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("no LoRA adapters") && message.contains("--lora"), "{message}");
}

#[tokio::test]
async fn a_bad_update_changes_no_scale_and_names_what_is_wrong() {
    let engine = MockEngine::script(vec![]);
    engine.set_loras(adapters());
    let app = app(&engine).await;
    let before = json(get(&app, "/lora-adapters").await).await.1;

    let (status, body) = json(post(&app, "/lora-adapters", "not json").await).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["error"]["message"].as_str().unwrap().contains("not valid JSON"));

    let cases = [
        (r#"{"id":0,"scale":1}"#, "array", Some("lora-adapters")),
        (r#"[1]"#, "entry 0 must be an object", Some("lora-adapters")),
        (r#"[{"scale":1}]"#, "entry 0.id is required", Some("lora-adapters")),
        (r#"[{"id":-1,"scale":1}]"#, "entry 0.id must be a whole number", Some("lora-adapters")),
        (
            r#"[{"id":4294967296,"scale":1}]"#,
            "entry 0.id 4294967296 does not fit in 32 bits",
            Some("lora-adapters"),
        ),
        (
            r#"[{"id":18446744073709551615,"scale":1}]"#,
            "entry 0.id 18446744073709551615 does not fit in 32 bits",
            Some("lora-adapters"),
        ),
        (r#"[{"id":0,"scale":"big"}]"#, "entry 0.scale must be a number", Some("lora-adapters")),
        (
            r#"[{"id":0,"scale":1,"other":2}]"#,
            "entry 0.other is not supported",
            Some("lora-adapters"),
        ),
        (r#"[{"id":0,"scale":0.1},{"id":9,"scale":1}]"#, "adapter id 9 does not exist", None),
    ];
    for (text, words, param) in cases {
        let (status, body) = json(post(&app, "/lora-adapters", text).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}: {body}");
        assert_eq!(body["error"]["param"], serde_json::json!(param), "{text}: {body}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains(words), "{text}: '{message}' should contain '{words}'");
        let after = json(get(&app, "/lora-adapters").await).await.1;
        assert_eq!(after, before, "{text}: a refused update changed the scales");
    }

    // An entry without a scale sets it to zero, as llama.cpp does; every other adapter is off.
    let (status, body) =
        json(post(&app, "/lora-adapters", r#"[{"id":0,"scale":1},{"id":1}]"#).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, after) = json(get(&app, "/lora-adapters").await).await;
    assert_eq!(after[0]["scale"], 1.0);
    assert_eq!(after[1]["scale"], 0.0);
}

#[tokio::test]
async fn every_generating_route_hands_the_lora_selection_to_the_engine() {
    let engine = MockEngine::script(vec![done(FinishReason::Stop, 1, 1)]).qwen();
    let app = app(&engine).await;
    let cases = [
        (
            "/v1/chat/completions",
            json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}],
                   "lora": [{"id": 0, "scale": 1.5}]}),
            vec![LoraSelection { id: 0, scale: 1.5 }],
        ),
        (
            "/v1/completions",
            json!({"model": "mock", "prompt": "hi", "lora": [{"id": 0, "scale": 0.5}]}),
            vec![LoraSelection { id: 0, scale: 0.5 }],
        ),
        (
            "/v1/messages",
            json!({"model": "mock", "max_tokens": 8,
                   "messages": [{"role": "user", "content": "hi"}],
                   "lora": [{"id": 0, "scale": 0.75}]}),
            vec![LoraSelection { id: 0, scale: 0.75 }],
        ),
        (
            "/v1/responses",
            json!({"model": "mock", "input": "hi", "lora": [{"id": 0, "scale": 0.25}]}),
            vec![LoraSelection { id: 0, scale: 0.25 }],
        ),
    ];
    for (path, body, want) in cases {
        let (status, answer) = json(post(&app, path, &body.to_string()).await).await;
        assert_eq!(status, StatusCode::OK, "{path}: {answer}");
        let request = engine.submitted().pop().unwrap_or_else(|| panic!("{path}: no request"));
        assert_eq!(request.lora, Some(want), "{path}");
    }
    // Without the field the engine gets no selection (the model's global scales).
    let (status, _) =
        json(post(&app, "/v1/completions", r#"{"model":"mock","prompt":"hi"}"#).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(engine.submitted().pop().unwrap().lora, None);
}
