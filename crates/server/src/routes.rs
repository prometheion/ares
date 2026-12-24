//! The routes of the server that are no API's own: the health check, the
//! model list and, in router mode, the loads, unloads and events of models,
//! and what is not found; and what every handler uses: [`App`], the model a
//! request names ([`model_of`]), the body ([`read_body`]), the ids of
//! requests, and the JSON and SSE responses.

use std::convert::Infallible;
use std::num::NonZero;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ares_api::RequestId;
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, header};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use tokio::sync::Semaphore;

use crate::Config;
use crate::bridge::Stop;
use crate::defaults::LIMIT_HEADER;
use crate::error::ApiError;
use crate::models::{Lease, Listed, ModelEvent, Models};
use crate::openai::reply::model_list;
use crate::openai::request::{members, read_json};

/// What every handler needs.
#[derive(Clone)]
pub(crate) struct App {
    pub models: Arc<Models>,
    pub config: Config,
    pub stop: Stop,
    /// The streams that survive their connections (`replay`).
    pub streams: Arc<crate::replay::Streams>,
}

/// The layer that tells whoever asks a server that loads its one model that it does
/// ([`Config::tells_the_load`]; `None`: every route answers as it is). Until the first load has
/// ended, a route answers 503 with `Loading model`, as llama-server does, and how far the load is
/// (`load`, as `/v1/models` has it): `/health` as well, so that nothing takes the server for ready
/// that waits for its 200. Open are `/models/sse`, which tells of the load itself, and what runs
/// the model, which waits for the load; but not for a first start that measures, which is told, as
/// it takes minutes.
pub(crate) async fn until_loaded(
    State(models): State<Option<Arc<Models>>>,
    request: Request,
    next: axum::middleware::Next,
) -> Response {
    let Some(load) = models.and_then(|models| models.first_load()) else {
        return next.run(request).await;
    };
    let (path, post) = (request.uri().path(), request.method() == axum::http::Method::POST);
    let runs = post && path.starts_with("/v1/") && load.first.is_none();
    if runs || path == "/models/sse" {
        return next.run(request).await;
    }
    let error = ApiError::loading(&load);
    let mut body = ares_api::Json::object([(
        "error",
        ares_api::Json::object([
            ("message", error.message.as_str().into()),
            ("type", error.kind.into()),
            ("code", u32::from(error.status.as_u16()).into()),
        ]),
    )]);
    body.insert("load", crate::openai::reply::load_json(&load));
    let mut response = (error.status, json_body(&body)).into_response();
    if let Some(seconds) = error.retry_after {
        response.headers_mut().insert(header::RETRY_AFTER, seconds.into());
    }
    response.extensions_mut().insert(Quiet);
    response.extensions_mut().insert(crate::error::Refused(error));
    response
}

pub(crate) async fn health() -> Response {
    json_body(&ares_api::Json::object([("status", "ok".into())]))
}

/// `GET /v1/models`: every model, and with each what a field means that a
/// request to it leaves out (`defaults`, under the names of the fields) and
/// the most tokens of a reply, if the model has such a limit.
pub(crate) async fn models(State(app): State<App>) -> Response {
    let listed = app.models.list();
    let mut list = model_list(&listed);
    if let Some(ares_api::Json::Array(models)) = list.get_mut("data") {
        for (model, listed) in models.iter_mut().zip(&listed) {
            model.insert("defaults", listed.defaults.fields());
            if let Some(limit) = listed.defaults.max_tokens_limit {
                model.insert("max_tokens_limit", limit.into());
            }
        }
    }
    json_body(&list)
}

/// The model a request names, loaded if it was not, which the request waits
/// for: behind a load that runs, and behind the requests of a model that has
/// to make room. A request that names none (`model` empty) gets the one model
/// of the server ([`wanted`]), and so does one that names a model the server
/// does not have, when it serves one model alone ([`Models::acquire`]).
/// `model` becomes the id the engine knows the model by, which is what the
/// answer says, whatever name the request used. A client that goes away gives
/// the wait up, and so does the end of the server.
pub(crate) async fn model_of(app: &App, model: &mut String) -> Result<Lease, ApiError> {
    if model.is_empty() {
        *model = wanted(app, None)?;
    }
    let mut stop = app.stop.clone();
    let lease = tokio::select! {
        lease = app.models.acquire(model) => lease?,
        error = stop.raised() => return Err(error),
    };
    lease.id().clone_into(model);
    Ok(lease)
}

/// [`model_of`] for a caller that holds `held` while it waits
/// ([`Models::acquire_beside`]): `None` when the load waits for room that one
/// of them is to give.
pub(crate) async fn model_beside(
    app: &App,
    model: &mut String,
    held: &[&Lease],
) -> Result<Option<Lease>, ApiError> {
    if model.is_empty() {
        *model = wanted(app, None)?;
    }
    let mut stop = app.stop.clone();
    let lease = tokio::select! {
        lease = app.models.acquire_beside(model, held) => lease?,
        error = stop.raised() => return Err(error),
    };
    if let Some(lease) = &lease {
        lease.id().clone_into(model);
    }
    Ok(lease)
}

/// The one rule for a request that names a model, on every route: the name
/// the request gives (`asked`), or, when it gives none or an empty one, the
/// only model of the server. With several models a request without a name is
/// refused (400) with the ids to choose from; a name that no model has stays
/// what it is (404, in `model_of` and the loads). The rule ends here: what a
/// name no model has is served by, when the server serves one model alone,
/// is [`Models::acquire`]'s.
pub(crate) fn wanted(app: &App, asked: Option<String>) -> Result<String, ApiError> {
    if let Some(name) = asked.filter(|name| !name.is_empty()) {
        return Ok(name);
    }
    match app.models.offered().as_slice() {
        [only] => Ok(only.clone()),
        offered => Err(unnamed_model(offered)),
    }
}

/// The refusal of a request that names no model when the server does not
/// serve exactly one: it says which ids can be named.
pub(crate) fn unnamed_model(offered: &[String]) -> ApiError {
    let message = if offered.is_empty() {
        "no model is served".to_owned()
    } else {
        format!(
            "several models are served: name one in model (or ?model=<id>): {}",
            offered.join(", ")
        )
    };
    ApiError::invalid_param("model", message)
}

/// The body of `POST /models/load` and `/models/unload`.
fn named_model(body: &[u8]) -> Result<String, ApiError> {
    let json = read_json(body)?;
    let mut name = None;
    for (key, value) in members(&json)? {
        match (key.as_str(), value) {
            ("model", ares_api::Json::String(model)) => name = Some(model.clone()),
            ("model", _) => return Err(ApiError::invalid_param("model", "model is a string")),
            (other, _) => {
                return Err(ApiError::invalid_param(
                    other,
                    format!("'{other}' is not a member of this request: it has 'model'"),
                ));
            }
        }
    }
    name.ok_or_else(|| ApiError::invalid_param("model", "model is required"))
}

/// `POST /models/load`: puts a model in the line of loads and answers at
/// once; the load shows in `GET /v1/models` and in `GET /models/sse`.
pub(crate) async fn load_model(State(app): State<App>, request: Request) -> Response {
    let asked = async {
        let name = named_model(&read_body(request, &app.config).await?)?;
        app.models.ask_load(&name)?;
        Ok::<_, ApiError>(json_response(r#"{"success":true}"#.to_owned()))
    };
    asked.await.unwrap_or_else(IntoResponse::into_response)
}

/// `POST /models/unload`: the model gets no new requests and is unloaded
/// when those that run have ended. Answers at once.
pub(crate) async fn unload_model(State(app): State<App>, request: Request) -> Response {
    let asked = async {
        let name = named_model(&read_body(request, &app.config).await?)?;
        app.models.ask_unload(&name)?;
        Ok::<_, ApiError>(json_response(r#"{"success":true}"#.to_owned()))
    };
    asked.await.unwrap_or_else(IntoResponse::into_response)
}

fn status_event(
    model: &str,
    status: &str,
    reason: Option<&str>,
    load: Option<&crate::progress::Load>,
) -> Result<SseEvent, Infallible> {
    use ares_api::Json;
    let mut data = Json::object([("status", status.into())]);
    if let Some(reason) = reason {
        data.insert("reason", reason.into());
    }
    if let Some(load) = load {
        data.insert("load", crate::openai::reply::load_json(load));
    }
    let event =
        Json::object([("model", model.into()), ("event", "model_status".into()), ("data", data)]);
    Ok(SseEvent::default().data(json_text(&event)))
}

/// `GET /models/sse`: the state of every model as it is, then every change.
pub(crate) async fn model_events(State(app): State<App>) -> Response {
    let (now, changes) = app.models.watch();
    let first = now.into_iter().map(|Listed { status, load, .. }| {
        let ModelEvent { model, status, reason } = status;
        status_event(&model, status, reason.as_deref(), load.as_ref())
    });
    // While a model loads its progress is told every two seconds, as events of its status.
    let models = app.models.clone();
    let progress = futures_util::stream::unfold(
        tokio::time::interval(std::time::Duration::from_secs(2)),
        move |mut tick| {
            let models = models.clone();
            async move {
                loop {
                    tick.tick().await;
                    let loading: Vec<_> = models
                        .list()
                        .into_iter()
                        .filter_map(|m| m.load.map(|load| (m.status, load)))
                        .map(|(ModelEvent { model, status, reason }, load)| {
                            status_event(&model, status, reason.as_deref(), Some(&load))
                        })
                        .collect();
                    if !loading.is_empty() {
                        return Some((futures_util::stream::iter(loading), tick));
                    }
                }
            }
        },
    )
    .flatten();
    let later = futures_util::stream::unfold(changes, |mut changes| async move {
        loop {
            match changes.recv().await {
                Ok(ModelEvent { model, status, reason }) => {
                    return Some((status_event(&model, status, reason.as_deref(), None), changes));
                }
                // A reader too slow for the changes misses some; the next
                // ones are still true.
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    let later = futures_util::stream::select(later, progress);
    sse_response(futures_util::stream::iter(first).chain(later), Some(KeepAlive::default()))
}

/// The value of `model` in the query of a URL (`?model=<id>`), with its
/// percent escapes read.
pub(crate) fn model_in_query(query: Option<&str>) -> Option<String> {
    query_value(query, "model")
}

/// The value of `name` in the query of a URL (`?name=<value>`), with its
/// percent escapes read; the first of a name that is given twice.
pub(crate) fn query_value(query: Option<&str>, name: &str) -> Option<String> {
    let value = query?
        .split('&')
        .find_map(|pair| pair.strip_prefix(name).and_then(|rest| rest.strip_prefix('=')))?;
    let mut bytes = Vec::with_capacity(value.len());
    let mut rest = value.as_bytes();
    while let [first, tail @ ..] = rest {
        let escaped = match (first, tail) {
            (b'%', [high, low, ..]) => std::str::from_utf8(&[*high, *low])
                .ok()
                .and_then(|hex| u8::from_str_radix(hex, 16).ok()),
            _ => None,
        };
        match escaped {
            Some(byte) => {
                bytes.push(byte);
                rest = &tail[2..];
            }
            None => {
                bytes.push(if *first == b'+' { b' ' } else { *first });
                rest = tail;
            }
        }
    }
    String::from_utf8(bytes).ok()
}

/// Writes every refusal and failure that a client gets as its response into
/// the log, with its route: the error the response carries
/// ([`Refused`](crate::error::Refused): its status, code and message), or its
/// status alone. A failure in the middle of a stream is told where the stream
/// writes it.
pub(crate) async fn tell_refusals(request: Request, next: axum::middleware::Next) -> Response {
    let (method, uri) = (request.method().clone(), request.uri().clone());
    let response = next.run(request).await;
    let status = response.status();
    let quiet = response.extensions().get::<Quiet>().is_some();
    if status.is_client_error() || status.is_server_error() {
        let at = format!("{method} {}", uri.path());
        match response.extensions().get::<crate::error::Refused>() {
            // A path nobody serves is a client's guess (a page that probes,
            // a scanner), not a fault of a request: debug. A route that
            // refuses with a 404 of its own (a stored response) stays a warning.
            // Nor is a monitor's look at a server that loads one.
            Some(refused) if quiet => {
                tracing::debug!("{at}: {status} {}", refused.0.message);
            }
            Some(refused) => refused.0.tell(&at),
            None => tracing::warn!("{at}: {status}"),
        }
    }
    response
}

/// Marks the response to a path no route has, and one of [`until_loaded`], for
/// [`tell_refusals`].
#[derive(Clone, Copy)]
struct Quiet;

pub(crate) async fn not_found(request: Request) -> Response {
    let mut response = ApiError::not_found(request.uri().path()).into_response();
    response.extensions_mut().insert(Quiet);
    response
}

pub(crate) async fn method_not_allowed(request: Request) -> ApiError {
    ApiError::method_not_allowed(request.method().as_str(), request.uri().path())
}

/// Says in a header of `response` that the reply got `lowered` tokens at
/// most in place of the larger limit its request asked for
/// ([`LIMIT_HEADER`]); nothing for a request the model's limit left alone.
pub(crate) fn with_limit(mut response: Response, lowered: Option<u32>) -> Response {
    if let Some(limit) = lowered {
        response.headers_mut().insert(HeaderName::from_static(LIMIT_HEADER), limit.into());
    }
    response
}

/// The response of a stream of events. `keep_alive` is what goes out while
/// the engine has nothing to say.
pub(crate) fn sse_response<S>(events: S, keep_alive: Option<KeepAlive>) -> Response
where
    S: futures_util::Stream<Item = Result<SseEvent, Infallible>> + Send + 'static,
{
    let mut response = match keep_alive {
        Some(keep_alive) => Sse::new(events).keep_alive(keep_alive).into_response(),
        None => Sse::new(events).into_response(),
    };
    // Reverse proxies that buffer would hold the tokens back.
    response
        .headers_mut()
        .insert(HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
    response
}

/// The pings of a stream: the route's own (`route`, every 15 s of silence),
/// at the interval a request asks for with llama.cpp's `sse_ping_interval`
/// (seconds of silence before a ping; 0 or -1: none), as llama.cpp's server
/// sends them while a stream stays silent (`tools/server/server-context.cpp` of
/// <https://github.com/ggml-org/llama.cpp>, commit d92ea9b, MIT).
pub(crate) fn pings(route: KeepAlive, asked: Option<i32>) -> Option<KeepAlive> {
    match asked {
        None => Some(route),
        Some(seconds) if seconds > 0 => {
            Some(route.interval(std::time::Duration::from_secs(seconds.unsigned_abs().into())))
        }
        Some(_) => None,
    }
}

/// Reads the whole body, refusing more than the configuration's limit of
/// bytes, and a body that does not arrive within its timeout.
///
/// The limit is enforced here and not by the framework's extractors so that
/// the refusal comes out in the same error format as every other one, and so
/// that a prompt with a long context (megabytes of JSON) is allowed on
/// purpose instead of hitting the framework's small default.
pub(crate) async fn read_body(request: Request, config: &Config) -> Result<Vec<u8>, ApiError> {
    let timeout = config.timeout;
    tokio::time::timeout(timeout, read_whole(request, config.max_body_bytes))
        .await
        .unwrap_or_else(|_| Err(ApiError::too_slow(timeout)))
}

/// What `read` makes of a request's body, on a thread that may wait: a PDF waits for the
/// process that reads it (`documents`, up to a minute for one that hangs) and pictures are
/// decoded, and on a worker of the async runtime every other request and stream of that worker
/// would wait with them.
///
/// Bodies wait for a turn, without a thread, where many come at once: a read keeps its thread,
/// and the counts of prompts, the statistics and the loads of models need threads of the same
/// pool. The bodies that may carry a PDF (`with_pdf`, [`crate::documents::may_have_pdf`]) have
/// turns of their own, one a processor, so that PDFs that take long keep other PDFs waiting and
/// not the rest, which have two a processor.
pub(crate) async fn read_apart<T: Send + 'static>(
    with_pdf: bool,
    read: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    /// Far below the 512 threads of the pool, whatever the machine.
    fn turns(a_processor: usize) -> Semaphore {
        let processors = std::thread::available_parallelism().map_or(4, NonZero::get);
        Semaphore::new((a_processor * processors).min(128))
    }
    static PDFS: LazyLock<Semaphore> = LazyLock::new(|| turns(1));
    static OTHERS: LazyLock<Semaphore> = LazyLock::new(|| turns(2));
    let turns = if with_pdf { &PDFS } else { &OTHERS };
    let turn = turns.acquire().await.expect("nothing closes it");
    // The turn ends with the read, which goes on when the client has gone.
    let read = move || {
        let _turn = turn;
        read()
    };
    tokio::task::spawn_blocking(read)
        .await
        .unwrap_or_else(|e| Err(ApiError::internal(format!("the request's body was lost: {e}"))))
}

async fn read_whole(request: Request, limit: usize) -> Result<Vec<u8>, ApiError> {
    let declared = request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok());
    if declared.is_some_and(|len| len > limit) {
        return Err(ApiError::too_large(limit));
    }
    let mut chunks = request.into_body().into_data_stream();
    let mut body = Vec::with_capacity(declared.unwrap_or(0).min(1 << 20));
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk
            .map_err(|e| ApiError::invalid(format!("could not read the request body: {e}")))?;
        if body.len() + chunk.len() > limit {
            return Err(ApiError::too_large(limit));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Ids are unique within the process and, because the counter starts at the
/// time of the first request, almost surely across restarts, so that a
/// `chatcmpl-...` id found in a client's log points at one request.
pub(crate) fn next_request_id() -> RequestId {
    static NEXT: LazyLock<AtomicU64> = LazyLock::new(|| {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        crate::say::numbers_from(nanos as u64);
        AtomicU64::new(nanos as u64)
    });
    RequestId(NEXT.fetch_add(1, Ordering::Relaxed))
}

pub(crate) fn json_response(body: String) -> Response {
    ([(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))], body).into_response()
}

/// A JSON value as the body of an answer.
pub(crate) fn json_body(value: &ares_api::Json) -> Response {
    json_response(json_text(value))
}

/// A JSON value as compact text.
pub(crate) fn json_text(value: &ares_api::Json) -> String {
    serde_json::to_string(value).expect("a JSON value is JSON")
}
