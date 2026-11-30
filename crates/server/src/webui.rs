//! The routes that llama.cpp's web UI calls besides chat, models and
//! properties, and that Ares answers in its own way: `GET /slots`, `GET` and
//! `POST /tools`, and the downloads of models (`POST` and `DELETE /models`).
//! `docs/dev/studies/llama-webui-routes.md` lists every route the UI calls and
//! what Ares does with each.
//!
//! - `GET /slots` (llama.cpp: the slots of the server, with `--slots`) is read
//!   by the UI to see whether every slot is idle before it sends a prompt only
//!   (a request with `n_predict: 0`) to fill the prompt cache. The list has the
//!   members the UI and the other clients of this route read: `id`, `n_ctx`
//!   and `is_processing`; the sequences that run are the first ones.
//! - `GET /tools` (llama.cpp: the tools its server runs itself, with `--tools`)
//!   is an empty list: Ares runs no tools. The UI then works with the tools
//!   that run in the browser and the MCP servers it reaches itself
//!   (`ui_agent` in `/props`). `POST /tools` is refused for the same reason.
//! - `POST` and `DELETE /models` start and end the download of a model from
//!   Hugging Face in llama.cpp's router; Ares serves the models its files and
//!   presets name, and downloads none.

use ares_api::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use crate::error::ApiError;
use crate::plan::DEFAULT_PARALLEL;
use crate::routes::{App, json_body, json_response, model_in_query, wanted};

/// `GET /slots[?model=<id>]`.
pub(crate) async fn slots(State(app): State<App>, request: Request) -> Response {
    let asked = model_in_query(request.uri().query());
    match try_slots(&app, asked).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn try_slots(app: &App, asked: Option<String>) -> Result<Response, ApiError> {
    let name = wanted(app, asked)?;
    let lease = app.models.loaded(&name).await?;
    let total = app
        .models
        .preset(lease.id())
        .and_then(|preset| preset.options.load.parallel)
        .unwrap_or(DEFAULT_PARALLEL);
    let engine = lease.engine();
    let context = engine
        .models()
        .into_iter()
        .find(|card| card.id == lease.id())
        .map_or(0, |card| card.context_length);
    let running = engine.stats().map_or(0, |stats| stats.sequences);
    let slots: Vec<Json> = (0..total)
        .map(|id| {
            Json::object([
                ("id", id.into()),
                ("n_ctx", context.into()),
                ("is_processing", (id < running).into()),
            ])
        })
        .collect();
    Ok(json_body(&Json::Array(slots)))
}

/// `GET /tools`: the tools the server runs itself, none.
pub(crate) async fn tools() -> Response {
    json_response("[]".to_owned())
}

/// `POST /tools`: there is no tool to run.
pub(crate) async fn run_tool() -> Response {
    ApiError {
        status: StatusCode::FORBIDDEN,
        code: "tools_disabled",
        ..ApiError::invalid(
            "this server runs no tools: a model's calls go back to the client, which runs them",
        )
    }
    .into_response()
}

/// `POST` and `DELETE /models`: downloads of models.
pub(crate) async fn download() -> Response {
    ApiError::unsupported(
        "this server serves the models its files and presets name and does not download \
         models: put the file in a preset (--models-preset)",
    )
    .into_response()
}
