//! What a model is and how it reads text: `GET /props`, `POST /tokenize` and
//! `POST /detokenize`, in the shapes of llama.cpp's server.
//!
//! `/tokenize` takes a text (`content`) and gives the tokens the engine reads
//! it as when it is the prompt of `/v1/completions`; or it takes a chat
//! request (`messages`, with `tools`, `chat_template_kwargs` and the other
//! fields of `/v1/chat/completions`) and gives the tokens of the prompt that
//! request comes to, through the chat template with the model's settings, as
//! `/v1/chat/completions/input_tokens` counts them. `with_pieces` adds the
//! text of each token: a string where the bytes are whole characters, else
//! the bytes. `/detokenize` takes `tokens` and gives the text they write in a
//! reply (`content`). A token the engine does not write as text (a control
//! token such as `<|im_end|>`) is the empty text in both.
//!
//! A text is read the one way a prompt of `/v1/completions` is, so that the
//! tokens are those a request gets: the text of a control token
//! (`<|im_start|>`) is that token, as llama-server reads it by default
//! (`parse_special: true`, which is accepted); `parse_special: false` and
//! `add_special`, llama.cpp's other switches, are refused by name.
//!
//! `/props` (`?model=<id>` when the server has several) says what a loaded
//! model is: its context, its chat template, what a request gets for the
//! fields it leaves out, what its template can do (tools, thinking and its
//! switches), and what input it takes: images when it was loaded with a
//! projector (`--mmproj`), as llama-server says it, which clients such as
//! Open WebUI read to offer an upload; never audio. `drafters` is Ares' own: what
//! the model drafts with and what its load left out, with why. `build_info` names the
//! binary ([`crate::BUILD_INFO`]), where llama-server names its build.
//!
//! The members are those llama.cpp's web UI reads (its `/props` at commit
//! f6d944f6d, see `docs/dev/studies/llama-webui-routes.md`): `role` (`model`, or
//! `router` for a server of several models, whose `/props` without a model is
//! the server's own and has no model in it), `model_alias`, `total_slots`, the
//! reasoning efforts the template honors (`chat_template_caps`), the sampler
//! defaults under llama.cpp's names (`typ_p`), and `ui_agent`.

use ares_api::{Json, Prompt};
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};

use crate::chat_body::Purpose;
use crate::error::ApiError;
use crate::generate::prepare;
use crate::models::{AcquireError, Lease};
use crate::openai::request::{self, Endpoint, Fields};
use crate::routes::{App, json_body, next_request_id, read_apart, read_body, wanted};

/// `GET /props`.
pub(crate) async fn props(State(app): State<App>, request: Request) -> Response {
    let asked = crate::routes::model_in_query(request.uri().query());
    match describe(&app, asked).await {
        Ok(body) => json_body(&body),
        Err(error) => error.into_response(),
    }
}

/// The loaded model a request names, or the only one of the server, and its
/// id. A model that is not loaded is not loaded for this.
async fn loaded(app: &App, asked: Option<String>) -> Result<(Lease, String), ApiError> {
    let lease = app.models.loaded(&wanted(app, asked)?).await?;
    let id = lease.id().to_owned();
    Ok((lease, id))
}

async fn describe(app: &App, asked: Option<String>) -> Result<Json, ApiError> {
    let router = app.models.offered().len() > 1;
    // A router's own properties: the server, not a model of it.
    if router && asked.is_none() {
        return Ok(router_body());
    }
    let name = wanted(app, asked)?;
    let lease = match app.models.loaded(&name).await {
        Ok(lease) => lease,
        Err(AcquireError::NotLoaded { model }) => return unloaded(app, &model, router).await,
        Err(error) => return Err(error.into()),
    };
    // The model's own id: the request may have named it otherwise.
    let id = lease.id().to_owned();
    let slots = slots_of(app, &id);
    let engine = lease.engine();
    let card = engine.models().into_iter().find(|card| card.id == id);
    let format = engine.chat_format(&id);
    let mut body =
        body_of(&id, lease.defaults(), format.as_ref(), engine.reads_images(&id), slots, router);
    body.insert("loaded", true.into());
    body.insert("drafters", drafters(lease.drafting()));
    if let Some(card) = &card {
        context(&mut body, card.context_length);
    }
    if let Some(template) = engine.chat_template(&id) {
        body.insert("chat_template", template.into());
    }
    Ok(body)
}

/// What a loaded model drafts with (`active`), and what its load left out with why (`left_out`,
/// with `named` where `--drafters` named it), so that a client sees when speculation it asked for
/// is off (#302).
fn drafters(drafting: &crate::models::Drafting) -> Json {
    let active = drafting.active.iter().map(|name| Json::from(name.as_str())).collect::<Vec<_>>();
    let left_out = drafting
        .left_out
        .iter()
        .map(|out| {
            Json::object([
                ("name", out.name.as_str().into()),
                ("why", out.why.as_str().into()),
                ("named", out.named.into()),
            ])
        })
        .collect::<Vec<_>>();
    Json::object([("active", Json::Array(active)), ("left_out", Json::Array(left_out))])
}

/// The sequences a model runs at once (`--parallel`).
fn slots_of(app: &App, name: &str) -> u32 {
    app.models
        .preset(name)
        .and_then(|preset| preset.options.load.parallel)
        .unwrap_or(crate::plan::DEFAULT_PARALLEL)
}

/// What `/props` says of a server of several models when no model is named.
fn router_body() -> Json {
    Json::object([
        ("role", "router".into()),
        ("build_info", crate::BUILD_INFO.into()),
        ("is_sleeping", false.into()),
        ("cors_proxy_enabled", false.into()),
        ("ui_agent", true.into()),
    ])
}

/// The context of the model, in the two members of `/props` that say it.
fn context(body: &mut Json, context: u32) {
    body.insert("context_length", context.into());
    if let Some(settings) = body.get_mut("default_generation_settings") {
        settings.insert("n_ctx", context.into());
    }
}

/// The members of `/props` that the model's defaults, what its template
/// declares and whether it reads images (`vision`) give, loaded or not.
fn body_of(
    id: &str,
    defaults: &crate::defaults::Defaults,
    format: Option<&ares_api::ChatFormat>,
    vision: bool,
    slots: u32,
    router: bool,
) -> Json {
    let thinking = format.and_then(|format| format.thinking.as_ref());
    let tools = format.is_some_and(|format| format.tools.is_some());
    let mut params = defaults.fields();
    // llama.cpp's own name of typical sampling, which its web UI reads.
    if let Some(typical) = params.get("typical_p").cloned() {
        params.insert("typ_p", typical);
    }
    if let Some(limit) = defaults.max_tokens_limit {
        params.insert("max_tokens_limit", limit.into());
    }
    let mut caps = Json::object([
        ("supports_tools", tools.into()),
        ("supports_tool_calls", tools.into()),
        ("supports_parallel_tool_calls", tools.into()),
        ("supports_reasoning", thinking.is_some().into()),
        ("supports_reasoning_effort", thinking.is_some_and(|t| t.effort).into()),
        ("supports_enable_thinking", thinking.is_some_and(|t| t.switchable()).into()),
        ("thinks_by_default", thinking.is_some_and(|t| t.on_by_default).into()),
    ]);
    if let Some(thinking) = thinking {
        let levels = crate::reasoning::effort_levels(thinking);
        caps.insert("reasoning_effort_levels", levels.into());
    }
    let mut body = Json::object([
        ("model", id.into()),
        ("model_alias", id.into()),
        ("role", if router { "router" } else { "model" }.into()),
        ("total_slots", slots.into()),
        ("build_info", crate::BUILD_INFO.into()),
        (
            "modalities",
            Json::object([
                ("vision", vision.into()),
                ("audio", false.into()),
                ("video", false.into()),
            ]),
        ),
        ("default_generation_settings", Json::object([("params", params)])),
        ("chat_template_caps", caps),
        ("is_sleeping", false.into()),
        ("cors_proxy_enabled", false.into()),
        ("ui_agent", tools.into()),
    ]);
    if let Some(thinking) = thinking {
        let reasoning = Json::object([
            ("start", thinking.start_tag().into()),
            ("end", thinking.end_tag().into()),
        ]);
        body.insert("reasoning", reasoning);
    }
    body
}

/// What `/props` says of a model that is not loaded, read from its preset and
/// its file without loading it: the same members as for a loaded model, with
/// `"loaded": false`, as `context_length` the context its preset names or else
/// the longest its file declares (a load decides what fits), and images read
/// when the preset names a projector.
async fn unloaded(app: &App, name: &str, router: bool) -> Result<Json, ApiError> {
    let preset = app.models.preset(name).ok_or_else(|| ApiError::not_found(name))?;
    let options = preset.options.load.clone();
    let looked_at = options.clone();
    let absent = tokio::task::spawn_blocking(move || crate::names::missing(&looked_at));
    if let Ok(Some(what)) = absent.await {
        // A model by name: there is no file to read yet.
        let vision = options.mmproj.is_some();
        let slots = slots_of(app, name);
        let defaults = &preset.options.defaults;
        let mut body = body_of(&preset.id, defaults, None, vision, slots, router);
        body.insert("loaded", false.into());
        body.insert("not_downloaded", format!("{what} is not downloaded yet").into());
        return Ok(body);
    }
    let described = tokio::task::spawn_blocking(move || crate::load::read_described(&options))
        .await
        .map_err(|e| ApiError::internal(format!("the description was lost: {e}")))?
        .map_err(|e| ApiError::internal(format!("model {}: {e}", preset.id)))?;
    let defaults = &preset.options.defaults;
    let vision = preset.options.load.mmproj.is_some();
    let slots = slots_of(app, name);
    let mut body = body_of(&preset.id, defaults, Some(&described.format), vision, slots, router);
    body.insert("loaded", false.into());
    if let Some(length) = described.context_length {
        context(&mut body, length);
    }
    if let Some(template) = described.chat_template {
        body.insert("chat_template", template.into());
    }
    Ok(body)
}

/// The most tokens `/tokenize` may return and `/detokenize` may take.
const MAX_TOKENS: usize = 1_000_000;
/// The most bytes of pieces `/tokenize` may return and `/detokenize` may write.
const MAX_TEXT_BYTES: usize = 16 << 20;

fn check_token_count(count: usize) -> Result<(), ApiError> {
    if count > MAX_TOKENS {
        return Err(ApiError::invalid(format!(
            "{count} tokens are more than the {MAX_TOKENS} this route serves"
        )));
    }
    Ok(())
}

fn check_text_bytes(bytes: usize) -> Result<(), ApiError> {
    if bytes > MAX_TEXT_BYTES {
        return Err(ApiError::invalid(format!(
            "{bytes} bytes are more than the {MAX_TEXT_BYTES} this route serves"
        )));
    }
    Ok(())
}

/// `POST /tokenize`.
pub(crate) async fn tokenize(State(app): State<App>, request: Request) -> Response {
    match try_tokenize(app, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn try_tokenize(app: App, request: Request) -> Result<Response, ApiError> {
    let body = read_body(request, &app.config).await?;
    let json = request::read_json(&body)?;
    let mut members = request::members(&json)?.to_vec();
    let with_pieces = take_bool(&mut members, "with_pieces")?;
    // llama-server's default, which is what is done.
    members.retain(|(key, value)| !(key == "parse_special" && *value == Json::Bool(true)));
    for name in ["add_special", "parse_special"] {
        if members.iter().any(|(key, value)| key == name && !value.is_null()) {
            return Err(ApiError::invalid_param(
                name,
                format!(
                    "{name} is not supported: a text is read as /v1/completions reads a prompt, \
                     so that the tokens are those a request gets"
                ),
            ));
        }
    }
    let (lease, prompt, model) = if members.iter().any(|(key, _)| key == "messages") {
        chat_prompt(&app, members, crate::documents::may_have_pdf(&body)).await?
    } else {
        text_prompt(&app, members).await?
    };
    let engine = lease.engine().clone();
    let token_model = model.clone();
    let tokens = blocking(move || engine.tokenize(&token_model, &prompt))
        .await
        .map_err(|e| ApiError::from_engine(&**lease.engine(), e))?;
    check_token_count(tokens.len())?;
    let pieces = if with_pieces {
        let engine = lease.engine().clone();
        let piece_model = model.clone();
        let ids = tokens.clone();
        let pieces = blocking(move || engine.pieces(&piece_model, &ids))
            .await
            .map_err(|e| ApiError::from_engine(&**lease.engine(), e))?;
        let bytes = pieces.iter().map(Vec::len).try_fold(0usize, |sum, n| {
            sum.checked_add(n).ok_or_else(|| ApiError::invalid("the pieces are too large"))
        })?;
        check_text_bytes(bytes)?;
        Some(pieces)
    } else {
        None
    };
    let tokens: Vec<Json> = match pieces {
        None => tokens.into_iter().map(Json::from).collect(),
        Some(pieces) => tokens
            .into_iter()
            .zip(pieces)
            .map(|(id, bytes)| {
                let piece = match String::from_utf8(bytes) {
                    Ok(text) => Json::from(text),
                    Err(bytes) => Json::from(bytes.into_bytes()),
                };
                Json::object([("id", id.into()), ("piece", piece)])
            })
            .collect(),
    };
    Ok(json_body(&Json::object([("tokens", Json::Array(tokens))])))
}

/// A chat request's prompt, as the chat route prepares it; `with_pdf` as `read_apart` takes it.
async fn chat_prompt(
    app: &App,
    mut members: Vec<(String, Json)>,
    with_pdf: bool,
) -> Result<(Lease, Prompt, String), ApiError> {
    // A name that is missing, null or empty is no name: the model that is loaded (503 if none),
    // as `named` takes it for the other forms.
    let unnamed = Fields(&members).string("model")?.is_none_or(str::is_empty);
    if unnamed {
        members.retain(|(key, _)| key != "model");
        let (_, id) = loaded(app, None).await?;
        members.push(("model".to_owned(), Json::String(id)));
    }
    let id = next_request_id();
    let read = move || request::from_json(Endpoint::Chat, &Json::Object(members), id);
    let mut parsed = read_apart(with_pdf, read).await?;
    let (_, lease) = prepare(app, &mut parsed, None, "chat", Purpose::Count).await?;
    Ok((lease, parsed.request.prompt, parsed.request.model))
}

/// A text, as `/v1/completions` reads its prompt.
async fn text_prompt(
    app: &App,
    members: Vec<(String, Json)>,
) -> Result<(Lease, Prompt, String), ApiError> {
    let fields = Fields(&members);
    let content = match fields.get("content") {
        Some(Json::String(text)) => text.clone(),
        Some(other) => {
            return Err(ApiError::invalid_param(
                "content",
                format!("content must be a string, got {}", other.kind()),
            ));
        }
        None => {
            return Err(ApiError::invalid_param(
                "content",
                "content (a text) or messages (a conversation) is required",
            ));
        }
    };
    refuse_others(&members, &["content", "model"])?;
    let (lease, model) = named(app, &fields).await?;
    Ok((lease, Prompt::Text(content), model))
}

/// `POST /detokenize`.
pub(crate) async fn detokenize(State(app): State<App>, request: Request) -> Response {
    match try_detokenize(app, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn try_detokenize(app: App, request: Request) -> Result<Response, ApiError> {
    let body = read_body(request, &app.config).await?;
    let json = request::read_json(&body)?;
    let members = request::members(&json)?;
    refuse_others(members, &["tokens", "model"])?;
    let fields = Fields(members);
    let wrong = || ApiError::invalid_param("tokens", "tokens must be an array of token ids");
    let tokens: Vec<u32> = match fields.get("tokens") {
        Some(Json::Array(items)) => {
            check_token_count(items.len())?;
            items
                .iter()
                .map(|item| match item {
                    Json::Int(id) => u32::try_from(*id).map_err(|_| wrong()),
                    Json::Uint(id) => u32::try_from(*id).map_err(|_| wrong()),
                    _ => Err(wrong()),
                })
                .collect::<Result<_, _>>()?
        }
        Some(_) => return Err(wrong()),
        None => return Err(ApiError::invalid_param("tokens", "tokens is required")),
    };
    let (lease, model) = named(&app, &fields).await?;
    let engine = lease.engine().clone();
    let pieces = blocking(move || engine.pieces(&model, &tokens))
        .await
        .map_err(|e| ApiError::from_engine(&**lease.engine(), e))?;
    let bytes = pieces.iter().map(Vec::len).try_fold(0usize, |sum, n| {
        sum.checked_add(n).ok_or_else(|| ApiError::invalid("the pieces are too large"))
    })?;
    check_text_bytes(bytes)?;
    let content = String::from_utf8_lossy(&pieces.concat()).into_owned();
    Ok(json_body(&Json::object([("content", content.into())])))
}

/// The model of a body's `model`, or the only one of the server: loaded if it
/// is not, as for a request that generates.
async fn named(app: &App, fields: &Fields<'_>) -> Result<(Lease, String), ApiError> {
    match fields.string("model")?.filter(|name| !name.is_empty()) {
        Some(name) => {
            let mut model = name.to_owned();
            let lease = crate::routes::model_of(app, &mut model).await?;
            Ok((lease, model))
        }
        None => loaded(app, None).await,
    }
}

/// Runs work that may take a while (tokenizing a long text) where waiting is
/// allowed.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ares_api::EngineError> + Send + 'static,
) -> Result<T, ares_api::EngineError> {
    tokio::task::spawn_blocking(work).await.unwrap_or_else(|e| {
        Err(ares_api::EngineError::Internal(format!("the work on the text was lost: {e}")))
    })
}

/// Takes a switch out of the members; it is not the chat request's.
fn take_bool(members: &mut Vec<(String, Json)>, name: &str) -> Result<bool, ApiError> {
    let Some(at) = members.iter().position(|(key, _)| key == name) else { return Ok(false) };
    match members.remove(at).1 {
        Json::Bool(value) => Ok(value),
        Json::Null => Ok(false),
        other => Err(ApiError::invalid_param(
            name,
            format!("{name} must be a boolean, got {}", other.kind()),
        )),
    }
}

/// Refuses a member that is not one of `known`.
fn refuse_others(members: &[(String, Json)], known: &[&str]) -> Result<(), ApiError> {
    match members.iter().find(|(key, value)| !known.contains(&key.as_str()) && !value.is_null()) {
        Some((key, _)) => Err(ApiError::invalid_param(
            key.as_str(),
            format!("'{key}' is not a member of this request: it has {}", known.join(", ")),
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_and_text_limits_are_enforced_at_the_bound() {
        assert!(check_token_count(MAX_TOKENS).is_ok());
        let error = check_token_count(MAX_TOKENS + 1).unwrap_err();
        assert!(error.message.contains("1000000"), "{}", error.message);
        assert!(check_text_bytes(MAX_TEXT_BYTES).is_ok());
        let error = check_text_bytes(MAX_TEXT_BYTES + 1).unwrap_err();
        assert!(error.message.contains("16777216"), "{}", error.message);
    }
}
