//! A PDF is read in a process of its own (`documents.rs`): a reader that dies
//! on a file, as the release build's parser ends its process on a panic
//! (`panic = "abort"`), refuses that request with a 400, and the server goes
//! on serving. The reader of this test's process dies on every PDF; the other
//! suites read theirs with the `ares` binary. The `ares` binary's own reader
//! bounds itself before it meets a PDF: no core dump, a cap on its memory.

mod common;

use std::io::Read;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use common::*;
use serde_json::json;

const CHAT: &str = "/v1/chat/completions";

/// A chat request with a file part of `data`.
fn chat_with_file(data: &str) -> String {
    json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Summarize:"},
        {"type": "file", "file": {"filename": "report.pdf", "file_data": data}}]}]})
    .to_string()
}

#[tokio::test]
async fn a_reader_that_dies_on_a_pdf_refuses_it_and_the_server_serves_on() {
    // The reader reads the PDF and aborts, as an `ares` built for release does on a panic
    // of the parser, and leaves no core dump. Named before the routes name the `ares` binary,
    // it is the one they use.
    let reader = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dying-pdf-reader");
    let script =
        "#!/bin/sh\nulimit -c 0\ncat >/dev/null\necho 'the parser panicked' >&2\nkill -ABRT $$\n";
    std::fs::write(&reader, script).unwrap();
    std::fs::set_permissions(&reader, std::fs::Permissions::from_mode(0o755)).unwrap();
    ares_server::read_files_with(reader);
    let engine = instant();
    let app = app(&engine).await;

    // "%PDF-1.4" in base64, with a page that the reader never gets to.
    let pdf = "data:application/pdf;base64,JVBERi0xLjQKJSBhIHBhZ2U=";
    for _ in 0..2 {
        let (status, error) = json(post(&app, CHAT, &chat_with_file(pdf)).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        let message = error["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains("the PDF cannot be read (the reader failed on it)"), "{message}");
        assert_eq!(error["error"]["param"], "messages[0].content[1].file", "{error}");
    }
    assert!(engine.submitted().is_empty(), "no request with a refused PDF reached the engine");

    // The server serves on: a text document and a plain message.
    let text = "data:text/plain;base64,YWxwaGEK";
    let (status, body) = json(post(&app, CHAT, &chat_with_file(text)).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let plain = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    let (status, body) = json(post(&app, CHAT, &plain.to_string()).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(engine.submitted().len(), 2);
}

/// A limit of `/proc/<pid>/limits` (`name`: "Max core file size", ...): its soft and hard
/// values as the file writes them.
fn limit_of(limits: &str, name: &str) -> Option<(String, String)> {
    let line = limits.lines().find(|line| line.starts_with(name))?;
    let mut values = line[name.len()..].split_whitespace();
    Some((values.next()?.to_owned(), values.next()?.to_owned()))
}

#[test]
fn the_reader_leaves_no_core_dump_and_bounds_its_memory() {
    // The reader of the `ares` binary, started as the server starts it, waits for its PDF on
    // standard input while the test reads its limits. The test gives it a soft core size as
    // large as its hard one, so a reader that set nothing would show a core size above 0
    // wherever cores may be written at all.
    let mut command = Command::new(env!("CARGO_BIN_EXE_ares"));
    command.env(ares_server::PDF_READER, "0 0");
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    // SAFETY: between the fork and the exec only `getrlimit` and `setrlimit` run, which
    // take no lock and allocate nothing.
    unsafe {
        command.pre_exec(|| {
            let mut core = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
            if libc::getrlimit(libc::RLIMIT_CORE, &mut core) == 0 {
                core.rlim_cur = core.rlim_max;
                libc::setrlimit(libc::RLIMIT_CORE, &core);
            }
            Ok(())
        });
    }
    let mut reader = command.spawn().expect("the ares binary starts as a reader");
    let proc = format!("/proc/{}", reader.id());
    // SAFETY: a call without arguments.
    let root = unsafe { libc::geteuid() } == 0;
    let started = Instant::now();
    let (limits, owner) = loop {
        let limits = std::fs::read_to_string(format!("{proc}/limits")).unwrap_or_default();
        let owner = std::fs::metadata(format!("{proc}/status")).map(|m| m.uid()).ok();
        let core = limit_of(&limits, "Max core file size");
        let memory = limit_of(&limits, "Max address space");
        let bounded = core.as_ref().is_some_and(|(soft, hard)| soft == "0" && hard == "0")
            && memory.is_some_and(|(soft, _)| soft == (8u64 << 30).to_string())
            && (root || owner == Some(0));
        if bounded || started.elapsed() > Duration::from_secs(30) {
            break (limits, owner);
        }
        if reader.try_wait().unwrap().is_some() {
            break (limits, owner);
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(
        limit_of(&limits, "Max core file size"),
        Some(("0".to_owned(), "0".to_owned())),
        "the reader writes no core:\n{limits}"
    );
    assert_eq!(
        limit_of(&limits, "Max address space").map(|(soft, _)| soft),
        Some((8u64 << 30).to_string()),
        "the reader takes at most 8 GiB of address space:\n{limits}"
    );
    // A process that may not be dumped is never handed to the core handler; the kernel shows
    // it by giving its files under /proc to root.
    if !root {
        assert_eq!(owner, Some(0), "the reader may not be dumped ({proc}/status)");
    }

    // Given no PDF, it answers that it cannot read one, and ends.
    drop(reader.stdin.take());
    let mut answer = String::new();
    reader.stdout.take().unwrap().read_to_string(&mut answer).unwrap();
    assert!(reader.wait().unwrap().success());
    assert!(answer.starts_with("no\n"), "{answer}");
}
