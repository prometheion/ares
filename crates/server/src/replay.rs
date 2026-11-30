//! Streams that survive their connection: llama.cpp's stream replay.
//!
//! A streamed chat completion whose request carries the header
//! `X-Conversation-Id` is kept going when its connection ends (a page that is
//! reloaded, a tab that is closed, a phone that goes to sleep). Its bytes are
//! written into a buffer, a session, as they are produced, and the client reads
//! them from there; a client that comes back asks for the stream again from the
//! byte it had got to. This is what llama.cpp's web UI does with
//! `GET /v1/stream`, `POST /v1/streams/lookup` and `DELETE /v1/stream`.
//!
//! The design and the numbers are those of llama.cpp's `server-stream.cpp`
//! (<https://github.com/ggml-org/llama.cpp>, commit f6d944f6d, MIT; see
//! `THIRD-PARTY-NOTICES`): one session per conversation id, a buffer of at most
//! 4 MiB per session whose oldest bytes are dropped first (a client that asks
//! for a byte that is gone gets a 400), a session kept 300 seconds after its
//! stream ended, a lookup that answers only for the ids the client names (so
//! that the live sessions of others cannot be listed), and an id with a model
//! after `::` that the lookup of the id alone finds too. What is different
//! here:
//!
//! - The request runs in a task of its own from the moment it is read
//!   (`openai::try_completion`), its model's load and its prompt included, and
//!   its reply is written into the session by another; the client that sent the
//!   request reads the session from its first byte, as a client that comes back
//!   does. llama.cpp tees the bytes on their way to the wire and drains the
//!   rest after the wire dropped.
//! - A session is dropped when the sessions are looked at after its time ran
//!   out, not by a thread of its own.
//! - `DELETE` ends the generation (the request is cancelled in the engine);
//!   llama.cpp's lets it run to its end, unread.
//! - A request the server cannot keep a session for (the limit of sessions,
//!   all of them still streaming) streams as it would without the header.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use tokio::sync::Notify;

use crate::error::ApiError;
use crate::routes::{App, json_response, query_value, read_body};

/// The header that asks for a stream that survives its connection, and names
/// the conversation it belongs to.
pub(crate) const CONVERSATION_HEADER: &str = "x-conversation-id";

/// How long a session is kept after its stream ended.
pub(crate) const SESSION_KEPT: Duration = Duration::from_secs(300);
/// The most bytes of a stream that a session holds.
pub(crate) const SESSION_BYTES: usize = 4 << 20;
/// The most sessions at once: a session that ended makes room for a new one,
/// the oldest first.
pub(crate) const SESSIONS_MAX: usize = 256;

fn unix_seconds() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs())
}

/// What the bytes of a session say at an offset.
#[derive(Debug, PartialEq, Eq)]
enum Read {
    /// The bytes from the offset to the end of what is held.
    Bytes(Vec<u8>),
    /// Nothing yet: the stream is not over.
    Wait,
    /// The stream is over, and the offset is at its end.
    End,
    /// The offset is before what the session still holds.
    Lost,
}

#[derive(Default)]
struct Held {
    /// The newest bytes of the stream, at most [`SESSION_BYTES`].
    buffer: Vec<u8>,
    /// The bytes dropped from the front of the stream.
    dropped: usize,
    /// When the stream ended.
    ended: Option<Instant>,
    ended_at: u64,
}

/// The bytes of one stream.
pub(crate) struct Session {
    id: String,
    started_at: u64,
    cap: usize,
    held: Mutex<Held>,
    /// Raised when bytes come or the stream ends, for readers that wait.
    wake: Notify,
    cancelled: AtomicBool,
    /// Raised to the task that writes the session when the stream is ended
    /// from outside.
    halt: Notify,
}

impl Session {
    fn new(id: &str, cap: usize) -> Self {
        Self {
            id: id.to_owned(),
            started_at: unix_seconds(),
            cap,
            held: Mutex::new(Held::default()),
            wake: Notify::new(),
            cancelled: AtomicBool::new(false),
            halt: Notify::new(),
        }
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Adds bytes to the end of the stream, and drops the oldest ones that no
    /// longer fit. `false` once the stream has ended.
    fn append(&self, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        {
            let mut held = self.held();
            if held.ended.is_some() {
                return false;
            }
            if data.len() >= self.cap {
                // One piece larger than the buffer: only its tail is kept.
                held.dropped += held.buffer.len() + data.len() - self.cap;
                held.buffer.clear();
                held.buffer.extend_from_slice(&data[data.len() - self.cap..]);
            } else {
                let over = (held.buffer.len() + data.len()).saturating_sub(self.cap);
                held.buffer.drain(..over);
                held.dropped += over;
                held.buffer.extend_from_slice(data);
            }
        }
        self.wake.notify_waiters();
        true
    }

    /// Ends the stream: readers get what is there and then the end.
    fn finish(&self) {
        {
            let mut held = self.held();
            if held.ended.is_some() {
                return;
            }
            held.ended = Some(Instant::now());
            held.ended_at = unix_seconds();
        }
        self.wake.notify_waiters();
    }

    /// Ends the stream and tells the task that writes it to stop.
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.halt.notify_one();
        self.finish();
    }

    fn read(&self, offset: usize) -> Read {
        let held = self.held();
        if offset < held.dropped {
            return Read::Lost;
        }
        let end = held.dropped + held.buffer.len();
        if offset < end {
            return Read::Bytes(held.buffer[offset - held.dropped..].to_vec());
        }
        if held.ended.is_some() { Read::End } else { Read::Wait }
    }

    /// The next bytes from `offset` on, waiting for them; `None` at the end of
    /// the stream, or when `offset` is no longer held.
    async fn next(&self, offset: usize) -> Option<Vec<u8>> {
        loop {
            // Registered before the look, so that bytes that come between the
            // look and the wait are not missed.
            let woken = self.wake.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            match self.read(offset) {
                Read::Bytes(bytes) => return Some(bytes),
                Read::End | Read::Lost => return None,
                Read::Wait => woken.await,
            }
        }
    }

    /// The bytes the stream has had in all, the dropped ones too.
    fn total(&self) -> usize {
        let held = self.held();
        held.dropped + held.buffer.len()
    }

    fn dropped(&self) -> usize {
        self.held().dropped
    }

    fn ended_at(&self) -> Option<(Instant, u64)> {
        let held = self.held();
        held.ended.map(|at| (at, held.ended_at))
    }

    /// The session as the lookup of llama.cpp says it.
    fn status(&self) -> serde_json::Value {
        let ended = self.ended_at();
        serde_json::json!({
            "conversation_id": self.id,
            "is_done": ended.is_some(),
            "total_bytes": self.total(),
            "started_at": self.started_at,
            "completed_at": ended.map_or(0, |(_, at)| at),
        })
    }
}

/// The sessions of a server, by conversation id.
#[derive(Default)]
pub(crate) struct Streams {
    sessions: Mutex<HashMap<String, Arc<Session>>>,
}

impl Streams {
    fn map(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<Session>>> {
        self.sessions.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Drops the sessions that ended more than [`SESSION_KEPT`] ago.
    fn expire(map: &mut HashMap<String, Arc<Session>>, now: Instant) {
        map.retain(|_, session| {
            session.ended_at().is_none_or(|(at, _)| now.duration_since(at) < SESSION_KEPT)
        });
    }

    /// A new session for the conversation `id`, which takes the place of one
    /// it had (that one is cancelled). `None` when the server holds
    /// [`SESSIONS_MAX`] sessions that are all still streaming.
    fn create(&self, id: &str) -> Option<Arc<Session>> {
        self.create_with(id, SESSION_BYTES, SESSIONS_MAX)
    }

    fn create_with(&self, id: &str, cap: usize, most: usize) -> Option<Arc<Session>> {
        let session = Arc::new(Session::new(id, cap));
        let previous = {
            let mut map = self.map();
            Self::expire(&mut map, Instant::now());
            if !map.contains_key(id) && map.len() >= most {
                // The session that ended longest ago makes room.
                let oldest = map
                    .iter()
                    .filter_map(|(key, session)| session.ended_at().map(|(at, _)| (at, key)))
                    .min()
                    .map(|(_, key)| key.clone());
                let key = oldest?;
                map.remove(&key);
            }
            map.insert(id.to_owned(), session.clone())
        };
        if let Some(previous) = previous {
            previous.cancel();
        }
        Some(session)
    }

    fn get(&self, id: &str) -> Option<Arc<Session>> {
        let mut map = self.map();
        Self::expire(&mut map, Instant::now());
        map.get(id).cloned()
    }

    /// Takes the session of `id` out of the map when it is `session` (a new
    /// request of the conversation may have taken its place).
    fn remove(&self, id: &str, session: &Arc<Session>) {
        let mut map = self.map();
        if map.get(id).is_some_and(|held| Arc::ptr_eq(held, session)) {
            map.remove(id);
        }
    }

    /// The sessions of the conversations the client names: the session of an
    /// id, and the ones of the same id with a model (`<id>::<model>`).
    fn lookup(&self, ids: &[String]) -> Vec<Arc<Session>> {
        let mut map = self.map();
        Self::expire(&mut map, Instant::now());
        let mut found: Vec<Arc<Session>> = Vec::new();
        for id in ids {
            let with_model = format!("{id}::");
            for (key, session) in map.iter() {
                if (key == id || key.starts_with(&with_model))
                    && !found.iter().any(|known| Arc::ptr_eq(known, session))
                {
                    found.push(session.clone());
                }
            }
        }
        found.sort_by(|a, b| (a.started_at, &a.id).cmp(&(b.started_at, &b.id)));
        found
    }

    /// Ends the stream of a conversation and drops its session; nothing
    /// happens for an id that has none.
    fn stop(&self, id: &str) {
        let session = self.map().remove(id);
        if let Some(session) = session {
            session.cancel();
        }
    }

    /// Ends every stream and drops the sessions: for a server that stops.
    #[cfg(test)]
    fn clear(&self) {
        let sessions: Vec<_> = self.map().drain().map(|(_, session)| session).collect();
        for session in sessions {
            session.cancel();
        }
    }
}

/// The longest conversation id a request may name (the ids of the web UI are
/// UUIDs, with the model's name after them in a router).
pub(crate) const ID_LONGEST: usize = 512;

/// The conversation id a request names, if it asks for a stream that
/// survives its connection.
pub(crate) fn conversation_of(request: &Request) -> Result<Option<String>, ApiError> {
    let Some(value) = request.headers().get(CONVERSATION_HEADER) else { return Ok(None) };
    let value = value
        .to_str()
        .map_err(|_| ApiError::invalid("the header X-Conversation-Id is not text"))?
        .trim();
    if value.len() > ID_LONGEST {
        return Err(ApiError::invalid(format!(
            "the header X-Conversation-Id is longer than {ID_LONGEST} bytes"
        )));
    }
    Ok((!value.is_empty()).then(|| value.to_owned()))
}

/// What a client reads from a session, from `offset` on, until the stream
/// ends.
fn reading(session: Arc<Session>, offset: usize) -> Body {
    let chunks = futures_util::stream::unfold((session, offset), |(session, offset)| async move {
        let bytes = session.next(offset).await?;
        let offset = offset + bytes.len();
        Some((Ok::<_, std::convert::Infallible>(Bytes::from(bytes)), (session, offset)))
    });
    Body::from_stream(chunks)
}

/// What a stream is written into a session by: the request's hold on the
/// session it started. It is dropped without a stream (the request failed, or
/// its task ended some other way) and then ends the session, so that nothing
/// that waits for it waits for ever.
pub(crate) struct Keeping {
    streams: Arc<Streams>,
    session: Arc<Session>,
    /// Whether the session is still the request's to end.
    armed: bool,
}

impl Keeping {
    fn new(streams: Arc<Streams>, session: Arc<Session>) -> Self {
        Self { streams, session, armed: true }
    }

    /// Starts a session for the conversation `id`, if the server can keep one.
    pub(crate) fn start(app: &App, id: &str) -> Option<Self> {
        let session = app.streams.create(id)?;
        Some(Self::new(app.streams.clone(), session))
    }

    /// The request failed before it had a stream: nothing is left to find.
    pub(crate) fn abandon(self) {
        drop(self);
    }

    /// Runs the streamed `response` into the session, in a task of its own
    /// that goes on when the client is gone, and returns the response the
    /// client gets, which reads the session from its start. A response that is
    /// not a stream of events (an error) is returned as it is.
    pub(crate) fn keep(mut self, response: Response) -> Response {
        let is_stream = response.status().is_success()
            && response
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|kind| kind.starts_with("text/event-stream"));
        if !is_stream {
            // Dropped here: the session goes.
            return response;
        }
        self.armed = false;
        let (parts, body) = response.into_parts();
        let session = self.session.clone();
        let mut data = body.into_data_stream();
        let id = session.id.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    chunk = data.next() => match chunk {
                        Some(Ok(bytes)) => {
                            if !session.append(&bytes) {
                                break;
                            }
                        }
                        Some(Err(_)) | None => break,
                    },
                    () = session.halt.notified() => break,
                }
            }
            // The reply ends here, and with it the request in the engine, if
            // it is not over.
            drop(data);
            session.finish();
            tracing::debug!(conversation = %id, bytes = session.total(), "the stream is kept no more");
        });
        Response::from_parts(parts, reading(self.session.clone(), 0))
    }
}

impl Drop for Keeping {
    fn drop(&mut self) {
        if self.armed {
            self.streams.remove(&self.session.id, &self.session);
            self.session.cancel();
        }
    }
}

/// `GET /v1/stream?conv_id=<id>&from=<byte>`: the stream of a conversation
/// from a byte on, what is held of it and then what follows live.
pub(crate) async fn replay(State(app): State<App>, request: Request) -> Response {
    match try_replay(&app, &request) {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

fn gone(message: &str) -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        code: "stream_not_found",
        ..ApiError::invalid(message)
    }
}

fn try_replay(app: &App, request: &Request) -> Result<Response, ApiError> {
    let query = request.uri().query();
    let id = query_value(query, "conv_id")
        .filter(|id| !id.is_empty())
        .ok_or_else(|| ApiError::invalid_param("conv_id", "missing conversation id"))?;
    let session = app.streams.get(&id).ok_or_else(|| gone("stream not found or expired"))?;
    let from = match query_value(query, "from") {
        None => 0,
        Some(text) => text
            .parse::<usize>()
            .map_err(|_| ApiError::invalid_param("from", "invalid 'from' offset"))?,
    };
    if from < session.dropped() {
        return Err(ApiError::invalid_param(
            "from",
            "stream offset lost: the start of the stream is no longer held, please restart",
        ));
    }
    let mut response = Response::new(reading(session, from));
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, header::HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-cache"));
    headers.insert(
        header::HeaderName::from_static("x-accel-buffering"),
        header::HeaderValue::from_static("no"),
    );
    Ok(response)
}

/// `POST /v1/streams/lookup` with `{"conversation_ids": [...]}`: the sessions
/// of the conversations it names, and no others.
pub(crate) async fn lookup(State(app): State<App>, request: Request) -> Response {
    match try_lookup(&app, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn try_lookup(app: &App, request: Request) -> Result<Response, ApiError> {
    let body = read_body(request, &app.config).await?;
    let json: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid body: {error}")))?;
    let ids: Vec<String> = json
        .get("conversation_ids")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|id| id.as_str().filter(|id| !id.is_empty()).map(str::to_owned))
        .collect();
    let sessions: Vec<_> =
        app.streams.lookup(&ids).iter().map(|session| session.status()).collect();
    Ok(json_response(serde_json::Value::Array(sessions).to_string()))
}

/// `DELETE /v1/stream?conv_id=<id>`: the client's stop. The generation ends and
/// the session goes; for an id that has none it is the same, answered with
/// 204 all the same.
pub(crate) async fn stop(State(app): State<App>, request: Request) -> Response {
    let Some(id) = query_value(request.uri().query(), "conv_id").filter(|id| !id.is_empty()) else {
        return ApiError::invalid_param("conv_id", "missing conversation id").into_response();
    };
    app.streams.stop(&id);
    StatusCode::NO_CONTENT.into_response()
}

#[cfg(test)]
mod tests;
