use std::time::Duration;

use axum::body::Body;
use axum::http::{Response as HttpResponse, header};

use super::*;

fn bytes_of(read: Read) -> Vec<u8> {
    match read {
        Read::Bytes(bytes) => bytes,
        other => panic!("expected bytes, got {other:?}"),
    }
}

#[test]
fn a_session_holds_the_newest_bytes_and_says_which_are_gone() {
    let session = Session::new("a", 10);
    assert_eq!(session.read(0), Read::Wait);
    assert!(session.append(b"hello"));
    assert_eq!(bytes_of(session.read(0)), b"hello");
    assert_eq!(bytes_of(session.read(3)), b"lo");
    assert_eq!(session.read(5), Read::Wait);
    // Past the cap the oldest bytes go, and an offset before them is lost.
    assert!(session.append(b"-world!"));
    assert_eq!(session.total(), 12);
    assert_eq!(session.dropped(), 2);
    assert_eq!(session.read(1), Read::Lost);
    assert_eq!(bytes_of(session.read(2)), b"llo-world!");
    // A piece larger than the buffer keeps its tail only.
    assert!(session.append(b"0123456789abcdef"));
    assert_eq!(session.total(), 28);
    assert_eq!(session.dropped(), 18);
    assert_eq!(bytes_of(session.read(18)), b"6789abcdef");
    assert_eq!(session.read(17), Read::Lost);
    // An ended stream takes no more, and says where it ends.
    session.finish();
    assert!(!session.append(b"more"));
    assert_eq!(session.read(28), Read::End);
    assert_eq!(session.status()["is_done"], true);
    assert_eq!(session.status()["total_bytes"], 28);
}

#[tokio::test]
async fn a_reader_waits_for_the_bytes_and_for_the_end() {
    let session = Arc::new(Session::new("a", 100));
    let reader = {
        let session = session.clone();
        tokio::spawn(async move {
            let mut seen = Vec::new();
            while let Some(bytes) = session.next(seen.len()).await {
                seen.extend(bytes);
            }
            seen
        })
    };
    tokio::time::sleep(Duration::from_millis(20)).await;
    session.append(b"one ");
    tokio::time::sleep(Duration::from_millis(20)).await;
    session.append(b"two");
    session.finish();
    assert_eq!(reader.await.unwrap(), b"one two");
    // A reader that asks for an offset that is gone is told there is none.
    let small = Session::new("b", 4);
    small.append(b"abcdefgh");
    assert_eq!(small.next(0).await, None);
}

#[test]
fn a_conversation_has_one_session_and_a_new_one_ends_the_old() {
    let streams = Streams::default();
    let first = streams.create("conv").unwrap();
    first.append(b"data");
    let second = streams.create("conv").unwrap();
    assert!(first.cancelled.load(Ordering::Acquire));
    assert_eq!(first.read(4), Read::End);
    assert!(!second.cancelled.load(Ordering::Acquire));
    assert!(Arc::ptr_eq(&streams.get("conv").unwrap(), &second));
    assert!(streams.get("other").is_none());
    // A request that fails removes its own session, not a newer one.
    streams.remove("conv", &first);
    assert!(streams.get("conv").is_some());
    streams.remove("conv", &second);
    assert!(streams.get("conv").is_none());
}

#[test]
fn the_lookup_answers_for_the_names_it_is_given_and_for_their_models() {
    let streams = Streams::default();
    streams.create("a").unwrap().append(b"x");
    streams.create("a::org/model").unwrap();
    streams.create("a::other").unwrap().finish();
    streams.create("ab").unwrap();
    streams.create("b").unwrap();
    let names = |ids: &[&str]| {
        let ids: Vec<String> = ids.iter().map(|id| (*id).to_owned()).collect();
        let mut names: Vec<String> =
            streams.lookup(&ids).iter().map(|session| session.id.clone()).collect();
        names.sort();
        names
    };
    assert_eq!(names(&["a"]), ["a", "a::org/model", "a::other"]);
    assert_eq!(names(&["b", "a", "b"]), ["a", "a::org/model", "a::other", "b"]);
    assert!(names(&["c"]).is_empty());
    assert!(names(&[]).is_empty());
    let all = streams.lookup(&["a".to_owned()]);
    let held = all.iter().find(|session| session.id == "a").unwrap().status();
    assert_eq!(held["conversation_id"], "a");
    assert_eq!(held["is_done"], false);
    assert_eq!(held["total_bytes"], 1);
    assert_eq!(held["completed_at"], 0);
    assert!(held["started_at"].as_u64().unwrap() > 0);
}

#[test]
fn an_ended_session_is_kept_for_a_while_and_makes_room_for_a_new_one() {
    let streams = Streams::default();
    streams.create("done").unwrap().finish();
    streams.create("live").unwrap();
    let mut map = streams.map();
    // Before its time runs out it is there, after it, not.
    Streams::expire(&mut map, Instant::now() + SESSION_KEPT - Duration::from_secs(1));
    assert_eq!(map.len(), 2);
    Streams::expire(&mut map, Instant::now() + SESSION_KEPT + Duration::from_secs(1));
    assert!(map.contains_key("live"));
    assert!(!map.contains_key("done"));
    drop(map);

    // At the limit the session that ended makes room; with none that ended the
    // new request is not kept.
    let streams = Streams::default();
    streams.create_with("one", 10, 2).unwrap();
    streams.create_with("two", 10, 2).unwrap().finish();
    assert!(streams.create_with("three", 10, 2).is_some());
    assert!(streams.get("two").is_none() && streams.get("one").is_some());
    assert!(streams.create_with("four", 10, 2).is_none());
    // A conversation that has a session takes its place even at the limit.
    assert!(streams.create_with("one", 10, 2).is_some());
}

#[test]
fn a_stop_ends_the_stream_and_drops_the_session() {
    let streams = Streams::default();
    let session = streams.create("conv").unwrap();
    streams.stop("conv");
    assert!(session.cancelled.load(Ordering::Acquire));
    assert_eq!(session.read(0), Read::End);
    assert!(streams.get("conv").is_none());
    // The same for an id that has none.
    streams.stop("conv");
    streams.clear();
}

fn events(chunks: Vec<Vec<u8>>, then: Option<Duration>) -> Response {
    let stream = futures_util::stream::iter(chunks)
        .then(move |chunk| async move {
            if let Some(pause) = then {
                tokio::time::sleep(pause).await;
            }
            Ok::<_, std::convert::Infallible>(Bytes::from(chunk))
        })
        .boxed();
    HttpResponse::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn text_of(response: Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn a_kept_stream_reaches_its_client_and_can_be_read_again_from_a_byte() {
    let streams = Arc::new(Streams::default());
    let session = streams.create("conv").unwrap();
    let keeping = Keeping::new(streams.clone(), session.clone());
    let sent =
        vec![b"data: one\n\n".to_vec(), b"data: two\n\n".to_vec(), b"data: [DONE]\n\n".to_vec()];
    let response = keeping.keep(events(sent, Some(Duration::from_millis(5))));
    assert_eq!(response.headers()[header::CONTENT_TYPE], "text/event-stream");
    assert_eq!(response.headers()["x-accel-buffering"], "no");
    let whole = text_of(response).await;
    assert_eq!(whole, "data: one\n\ndata: two\n\ndata: [DONE]\n\n");
    // Read again, from the start and from the middle of a line.
    let again = text_of(Response::new(reading(session.clone(), 0))).await;
    assert_eq!(again, whole);
    let rest = text_of(Response::new(reading(session.clone(), 14))).await;
    assert_eq!(rest, &whole[14..]);
    assert_eq!(session.status()["is_done"], true);
}

#[tokio::test]
async fn a_stream_goes_on_when_its_client_is_gone_and_a_stop_ends_it() {
    let streams = Arc::new(Streams::default());
    let session = streams.create("conv").unwrap();
    let keeping = Keeping::new(streams.clone(), session.clone());
    let chunks: Vec<Vec<u8>> = (0..6).map(|n| format!("data: {n}\n\n").into_bytes()).collect();
    let response = keeping.keep(events(chunks, Some(Duration::from_millis(30))));
    // The client reads a first chunk and goes away.
    let mut body = response.into_body().into_data_stream();
    let first = body.next().await.unwrap().unwrap();
    assert_eq!(&first[..], b"data: 0\n\n");
    drop(body);
    // The stream is written to its end all the same.
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(session.status()["is_done"], true);
    let from = first.len();
    let rest = text_of(Response::new(reading(session.clone(), from))).await;
    assert_eq!(rest, "data: 1\n\ndata: 2\n\ndata: 3\n\ndata: 4\n\ndata: 5\n\n");

    // A stop ends a stream that is still running, and its client's body.
    let session = streams.create("running").unwrap();
    let keeping = Keeping::new(streams.clone(), session.clone());
    let chunks: Vec<Vec<u8>> = (0..200).map(|n| format!("data: {n}\n\n").into_bytes()).collect();
    let response = keeping.keep(events(chunks, Some(Duration::from_millis(20))));
    tokio::time::sleep(Duration::from_millis(100)).await;
    streams.stop("running");
    let text = tokio::time::timeout(Duration::from_secs(2), text_of(response))
        .await
        .expect("a stop ends the client's body");
    assert!(text.starts_with("data: 0\n\n") && !text.contains("data: 199"));
    assert!(streams.get("running").is_none());
}

#[tokio::test]
async fn an_error_is_no_stream_and_leaves_no_session() {
    let streams = Arc::new(Streams::default());
    let session = streams.create("conv").unwrap();
    let keeping = Keeping::new(streams.clone(), session);
    let refused = HttpResponse::builder()
        .status(StatusCode::BAD_REQUEST)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from("{\"error\":{}}"))
        .unwrap();
    let response = keeping.keep(refused);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(text_of(response).await, "{\"error\":{}}");
    assert!(streams.get("conv").is_none());
}
