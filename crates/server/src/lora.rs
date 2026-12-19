//! llama.cpp's `/lora-adapters` route: the loaded adapters and the global scales of requests
//! that name none.

use ares_api::Json;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};

use crate::error::ApiError;
use crate::routes::{App, json_body, model_in_query, read_body, wanted};

fn adapters_json(adapters: &[ares_api::LoraAdapter]) -> Json {
    // A scale is an f32; print its shortest f32 decimal so a posted 0.1 reads back as 0.1
    // rather than as the f64 0.10000000149011612.
    let scale = |value: f32| {
        let short: f64 = format!("{value}").parse().unwrap_or(f64::from(value));
        Json::from(short)
    };
    Json::Array(
        adapters
            .iter()
            .map(|a| {
                Json::object([
                    ("id", Json::from(a.id)),
                    ("path", Json::from(a.path.as_str())),
                    ("scale", scale(a.scale)),
                ])
            })
            .collect(),
    )
}

/// `GET /lora-adapters`: the adapters the loaded model has, with their current scales.
/// A model that is not loaded is not loaded for this.
pub(crate) async fn list(State(app): State<App>, request: Request) -> Response {
    let asked = model_in_query(request.uri().query());
    let answer = async move {
        let name = wanted(&app, asked)?;
        let lease = app.models.loaded(&name).await?;
        Ok::<_, ApiError>(json_body(&adapters_json(&lease.engine().lora_adapters())))
    };
    answer.await.unwrap_or_else(IntoResponse::into_response)
}

/// `POST /lora-adapters`: an array of `{id, scale}` entries sets the global scales; the answer
/// is `{"success": true}`, as llama.cpp's server answers. Adapters not named are set to zero,
/// and an empty array turns every adapter off. A model that is not loaded is not loaded for
/// this.
pub(crate) async fn set(State(app): State<App>, request: Request) -> Response {
    let asked = model_in_query(request.uri().query());
    let answer = async move {
        let body = read_body(request, &app.config).await?;
        let json: Json = serde_json::from_slice(&body)
            .map_err(|e| ApiError::invalid(format!("the request body is not valid JSON: {e}")))?;
        let Json::Array(items) = json else {
            return Err(ApiError::invalid_param("lora-adapters", "the body must be an array"));
        };
        let mut updates = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let Json::Object(members) = item else {
                return Err(ApiError::invalid_param(
                    "lora-adapters",
                    format!("entry {i} must be an object with id and scale"),
                ));
            };
            let mut id = None;
            let mut scale = 0.0;
            for (name, value) in members {
                match (name.as_str(), value) {
                    ("id", Json::Int(v)) if *v >= 0 => {
                        let id_value = u64::try_from(*v).expect("a non-negative i64 fits in u64");
                        id = Some(u32::try_from(id_value).map_err(|_| {
                            ApiError::invalid_param(
                                "lora-adapters",
                                format!("entry {i}.id {v} does not fit in 32 bits"),
                            )
                        })?);
                    }
                    ("id", Json::Uint(v)) => {
                        id = Some(u32::try_from(*v).map_err(|_| {
                            ApiError::invalid_param(
                                "lora-adapters",
                                format!("entry {i}.id {v} does not fit in 32 bits"),
                            )
                        })?);
                    }
                    ("id", _) => {
                        return Err(ApiError::invalid_param(
                            "lora-adapters",
                            format!("entry {i}.id must be a whole number"),
                        ));
                    }
                    ("scale", Json::Int(v)) => scale = *v as f32,
                    ("scale", Json::Uint(v)) => scale = *v as f32,
                    ("scale", Json::Float(v)) => scale = *v as f32,
                    ("scale", _) => {
                        return Err(ApiError::invalid_param(
                            "lora-adapters",
                            format!("entry {i}.scale must be a number"),
                        ));
                    }
                    (other, _) => {
                        return Err(ApiError::invalid_param(
                            "lora-adapters",
                            format!("entry {i}.{other} is not supported: give id and scale"),
                        ));
                    }
                }
            }
            let id = id.ok_or_else(|| {
                ApiError::invalid_param("lora-adapters", format!("entry {i}.id is required"))
            })?;
            if !scale.is_finite() {
                return Err(ApiError::invalid_param(
                    "lora-adapters",
                    format!("entry {i}.scale must be a finite number"),
                ));
            }
            updates.push((id, scale));
        }
        let name = wanted(&app, asked)?;
        let lease = app.models.loaded(&name).await?;
        let engine = lease.engine();
        if let Err(error) = engine.set_lora_adapters(&updates) {
            return Err(ApiError::from_engine(&**engine, error));
        }
        Ok::<_, ApiError>(json_body(&Json::object([("success", true.into())])))
    };
    answer.await.unwrap_or_else(IntoResponse::into_response)
}
