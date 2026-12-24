//! The drafts of a request in its log: at trace level, for each source of drafts, how many were
//! tested and accepted at each position of a draft, as llama.cpp prints the statistics of a
//! drafter; at the default level only the line of the request's totals. A scripted engine says
//! what the request's drafts were.

mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};

use ares_api::{Drafts, Event, FinishReason, Usage};
use common::*;
use serde_json::json;
use tracing::Level;

/// Where the lines of the log go in a test: a buffer.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn lines(&self) -> Vec<String> {
        String::from_utf8_lossy(&self.0.lock().unwrap()).lines().map(str::to_owned).collect()
    }
}

/// A request whose reply took 7 windows of MTP drafts and 2 of the n-gram drafter.
fn drafted() -> Usage {
    let mut drafts = Drafts { proposed: 20, accepted: 9, windows: 9, by_source: None };
    // MTP: windows of three drafts: the first position tested every time, the third rarely.
    for (tested, accepted) in [(3, 3), (3, 2), (2, 1), (1, 0), (1, 0), (2, 1), (3, 2)] {
        drafts.count_window(1, tested, accepted);
    }
    drafts.count_window(0, 2, 2);
    drafts.count_window(0, 1, 0);
    // The requested chains were longer than the prefixes that were tested.
    drafts.count_requested(1, 21);
    drafts.count_requested(0, 3);
    Usage { prompt_tokens: 5, completion_tokens: 12, drafts: Some(drafts), ..Usage::default() }
}

/// Runs one request that ends with `usage` and returns the lines the log got at `level`.
async fn logged(usage: Usage, level: Level) -> (String, Vec<String>) {
    let captured = Captured::default();
    let writer = captured.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(level)
        .with_writer(move || writer.clone())
        .finish();
    // The router runs on this thread (a test's runtime has one), so its lines come here.
    let _log = tracing::subscriber::set_default(subscriber);
    let engine = MockEngine::script(vec![
        text("hello"),
        Step::Send(Event::Done { finish: FinishReason::Stop, usage }),
    ]);
    let app = app(&engine).await;
    let body = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    let (status, answer) = json(post(&app, "/v1/chat/completions", &body.to_string()).await).await;
    assert_eq!(status, 200, "{answer}");
    let id = answer["id"].as_str().unwrap().trim_start_matches("chatcmpl-").to_owned();
    let lines = captured.lines().into_iter().filter(|line| line.contains(&id)).collect();
    (id, lines)
}

#[tokio::test]
async fn trace_level_has_the_acceptance_by_position_of_every_source_that_drafted() {
    let (id, lines) = logged(drafted(), Level::TRACE).await;
    let total = lines.iter().find(|l| l.contains("draft acceptance = ")).expect("the totals");
    assert!(total.contains(" INFO ") && total.contains(" 9 accepted /"), "{total}");
    let mtp = lines
        .iter()
        .find(|l| l.contains(&format!("request {id} spec statistics    mtp: ")))
        .unwrap_or_else(|| panic!("no line for mtp in {lines:#?}"));
    assert!(mtp.contains(" TRACE "), "{mtp}");
    // Seven windows; 15 drafts tested; accepted 3+2+1+0+0+1+2 = 9 over seven windows.
    assert!(
        mtp.contains("#windows =    7, #tested =    15, #acc =     9, #mean acc len = 2.29"),
        "{mtp}"
    );
    assert!(mtp.contains("#tested/pos = (7, 5, 3)"), "{mtp}");
    assert!(mtp.contains("#acc/pos = (5, 3, 1)"), "{mtp}");
    assert!(mtp.contains("#acc rate/pos = (0.714, 0.429, 0.143)"), "{mtp}");
    let ngram = lines
        .iter()
        .find(|l| l.contains(&format!("request {id} spec statistics  ngram: ")))
        .unwrap_or_else(|| panic!("no line for ngram in {lines:#?}"));
    assert!(
        ngram.contains("#tested/pos = (2, 1)") && ngram.contains("#acc/pos = (1, 1)"),
        "{ngram}"
    );
    assert!(
        lines.iter().all(|l| !l.contains("dflash: ")),
        "a source that made no drafts has no line: {lines:#?}"
    );
}

#[tokio::test]
async fn the_default_level_has_the_totals_and_each_sources_positions() {
    let (_, lines) = logged(drafted(), Level::INFO).await;
    let total = lines.iter().find(|l| l.contains("draft acceptance = ")).expect("the totals");
    assert!(total.contains("requested = 24, taken = 20"), "{total}");
    assert!(lines.iter().all(|l| !l.contains("spec statistics")), "{lines:#?}");
    let mtp = lines
        .iter()
        .find(|l| l.contains("drafts from mtp "))
        .unwrap_or_else(|| panic!("no mtp summary in {lines:#?}"));
    assert!(
        mtp.contains("requested = 21, windows = 7, tested = 15, accepted = 9")
            && mtp.contains("tested/pos = (7,5,3), accepted/pos = (5,3,1)"),
        "{mtp}"
    );
    let ngram = lines
        .iter()
        .find(|l| l.contains("drafts from ngram "))
        .unwrap_or_else(|| panic!("no ngram summary in {lines:#?}"));
    assert!(
        ngram.contains("requested = 3, windows = 2, tested = 3, accepted = 2")
            && ngram.contains("tested/pos = (2,1), accepted/pos = (1,1)"),
        "{ngram}"
    );
    assert!(
        lines.iter().all(|l| !l.contains("drafts from dflash ")),
        "a source that made no drafts has no summary: {lines:#?}"
    );
}

#[tokio::test]
async fn a_request_without_drafts_has_no_line_of_drafts_at_trace_level() {
    let (_, lines) =
        logged(Usage { drafts: Some(Drafts::default()), ..drafted() }, Level::TRACE).await;
    assert!(
        lines.iter().all(|l| !l.contains("draft acceptance") && !l.contains("spec statistics"))
    );
}
