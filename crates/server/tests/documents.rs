//! Documents as input on the three routes, text and PDF: the text goes into
//! the message where the part that carries it stands, as a block with the
//! file's name before it and a line that ends it; what is neither is refused
//! by its type or its bytes, and the file name decides nothing.

mod common;

use ares_api::Prompt;
use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, b)| n | u32::from(*b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn data_url(media: &str, bytes: &[u8]) -> String {
    format!("data:{media};base64,{}", base64(bytes))
}

/// A PDF of one page that shows `line`, or (`None`) one that only draws a
/// rectangle, as the page of a scan has a picture and no text.
fn pdf(line: Option<&str>) -> Vec<u8> {
    use lopdf::content::{Content, Operation};
    use lopdf::{Document, Object, Stream, dictionary};
    let mut document = Document::with_version("1.5");
    let pages = document.new_object_id();
    let font = document.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Courier",
    });
    let operations = match line {
        Some(line) => vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Td", vec![50.into(), 700.into()]),
            Operation::new("Tj", vec![Object::string_literal(line)]),
            Operation::new("ET", vec![]),
        ],
        None => vec![Operation::new("re", vec![10.into(), 10.into(), 99.into(), 99.into()])],
    };
    let content = Content { operations }.encode().unwrap();
    let mut stream = Stream::new(dictionary! {}, content);
    stream.compress().unwrap();
    let content = document.add_object(stream);
    let page = document.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages, "Contents" => content,
    });
    document.objects.insert(
        pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        }),
    );
    let catalog = document.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    document.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).unwrap();
    bytes
}

/// The text of the last message of the conversation a request put to the engine.
fn prompt_of(request: &ares_api::GenerateRequest) -> String {
    let Prompt::Chat { messages, .. } = &request.prompt else { panic!("a chat prompt") };
    messages.last().expect("a message").content.clone()
}

const BLOCK: &str = "--- File: notes.txt ---\nalpha\nbeta\n--- End of file ---";

#[tokio::test]
async fn a_file_part_of_the_chat_route_stands_in_the_text_where_it_is() {
    let file = json!({"type": "file", "file": {
        "filename": "notes.txt", "file_data": data_url("text/plain", b"alpha\nbeta\n")}});
    let message = |parts: Vec<Value>| {
        json!({"model": "mock", "messages": [{"role": "user", "content": parts}]}).to_string()
    };
    let text = |text: &str| json!({"type": "text", "text": text});

    let between =
        received(CHAT, &message(vec![text("Summarize:"), file.clone(), text("In one line.")]))
            .await;
    assert_eq!(prompt_of(&between), format!("Summarize:\n\n{BLOCK}\n\nIn one line."));
    // Alone, first, and last: no blank lines around what is not there.
    let alone = received(CHAT, &message(vec![file.clone()])).await;
    assert_eq!(prompt_of(&alone), BLOCK);
    let first = received(CHAT, &message(vec![file.clone(), text("What is it?")])).await;
    assert_eq!(prompt_of(&first), format!("{BLOCK}\n\nWhat is it?"));
    let last = received(CHAT, &message(vec![text("Read:\n"), file.clone()])).await;
    assert_eq!(prompt_of(&last), format!("Read:\n\n{BLOCK}"));
    // Two files, each its own block.
    let two = received(CHAT, &message(vec![file.clone(), file.clone()])).await;
    assert_eq!(prompt_of(&two), format!("{BLOCK}\n\n{BLOCK}"));
    // No name: the data alone, as base64 without a data URL.
    let bare = json!({"type": "file", "file": {"file_data": base64(b"hi")}});
    let unnamed = received(CHAT, &message(vec![bare])).await;
    assert_eq!(prompt_of(&unnamed), "--- File: document ---\nhi\n--- End of file ---");
    // The text of a message without a file is as it was.
    let plain = received(CHAT, &message(vec![text("a"), text("b")])).await;
    assert_eq!(prompt_of(&plain), "ab");
}

#[tokio::test]
async fn a_document_block_of_the_messages_route_is_read_in_its_three_forms() {
    let user = |blocks: Vec<Value>| {
        json!({"model": "mock", "max_tokens": 16,
               "messages": [{"role": "user", "content": blocks}]})
        .to_string()
    };
    let text = |text: &str| json!({"type": "text", "text": text});
    let text_source = json!({"type": "document", "title": "notes.txt",
        "source": {"type": "text", "media_type": "text/plain", "data": "alpha\nbeta\n"}});
    let base64_source = json!({"type": "document", "title": "notes.txt",
        "source": {"type": "base64", "media_type": "text/plain", "data": base64(b"alpha\nbeta\n")}});
    let content_source = json!({"type": "document", "title": "notes.txt",
        "source": {"type": "content", "content": [
            {"type": "text", "text": "alpha"}, {"type": "text", "text": "beta\n"}]}});
    for document in [text_source.clone(), base64_source, content_source] {
        let request =
            received(MESSAGES, &user(vec![text("Summarize:"), document, text("Briefly.")])).await;
        assert_eq!(prompt_of(&request), format!("Summarize:\n\n{BLOCK}\n\nBriefly."));
    }
    // The title is the name, the context stands before the text, citations may be off.
    let mut with = text_source.clone();
    with["context"] = json!("From the notes folder.");
    with["citations"] = json!({"enabled": false});
    let request = received(MESSAGES, &user(vec![with])).await;
    assert_eq!(
        prompt_of(&request),
        "--- File: notes.txt ---\nFrom the notes folder.\n\nalpha\nbeta\n--- End of file ---"
    );
    // A document before any text, and with no title.
    let mut untitled = text_source;
    untitled.as_object_mut().unwrap().remove("title");
    let request = received(MESSAGES, &user(vec![untitled, text("Go.")])).await;
    assert_eq!(
        prompt_of(&request),
        "--- File: document ---\nalpha\nbeta\n--- End of file ---\n\nGo."
    );
}

#[tokio::test]
async fn a_text_that_carries_the_name_of_a_pdf_is_read_as_text() {
    // A client that took the text out of `paper.pdf` itself sends it under
    // that name: the data is text, so it is read.
    let body = json!({"model": "mock", "max_tokens": 16, "messages": [{"role": "user", "content": [
        {"type": "document", "title": "paper.pdf",
         "source": {"type": "text", "media_type": "text/plain", "data": "extracted\n"}}]}]});
    let request = received(MESSAGES, &body.to_string()).await;
    assert_eq!(prompt_of(&request), "--- File: paper.pdf ---\nextracted\n--- End of file ---");
    let chat = json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "file", "file": {"filename": "Report.PDF",
         "file_data": data_url("text/plain", b"extracted")}}]}]});
    let request = received(CHAT, &chat.to_string()).await;
    assert_eq!(prompt_of(&request), "--- File: Report.PDF ---\nextracted\n--- End of file ---");
}

#[tokio::test]
async fn an_input_file_part_of_the_responses_route_is_read() {
    let body = json!({"model": "mock", "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Summarize:"},
        {"type": "input_file", "filename": "notes.txt",
         "file_data": data_url("text/plain", b"alpha\nbeta\n")},
        {"type": "input_text", "text": "Briefly."},
    ]}]});
    let request = received(RESPONSES, &body.to_string()).await;
    assert_eq!(prompt_of(&request), format!("Summarize:\n\n{BLOCK}\n\nBriefly."));
}

async fn refusal(path: &str, body: Value) -> (StatusCode, String, String) {
    let engine = instant();
    let (status, error) = json(post(&app(&engine).await, path, &body.to_string()).await).await;
    assert!(engine.submitted().is_empty(), "{error}");
    let message = error["error"]["message"].as_str().unwrap_or_default().to_owned();
    let param = error["error"]["param"].as_str().unwrap_or_default().to_owned();
    (status, param, message)
}

#[tokio::test]
async fn a_pdf_is_read_on_every_route() {
    let bytes = pdf(Some("Quarterly figures"));
    let block = "--- File: report.pdf ---\nQuarterly figures\n--- End of file ---";
    let chat = json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Summarize:"},
        {"type": "file", "file": {"filename": "report.pdf",
         "file_data": data_url("application/pdf", &bytes)}}]}]});
    let request = received(CHAT, &chat.to_string()).await;
    assert_eq!(prompt_of(&request), format!("Summarize:\n\n{block}"));

    let messages = |source: Value, context: Option<&str>| {
        let mut part = json!({"type": "document", "title": "report.pdf", "source": source});
        if let Some(context) = context {
            part["context"] = json!(context);
        }
        json!({"model": "mock", "max_tokens": 16,
               "messages": [{"role": "user", "content": [part]}]})
        .to_string()
    };
    let source = json!({"type": "base64", "media_type": "application/pdf", "data": base64(&bytes)});
    let request = received(MESSAGES, &messages(source.clone(), None)).await;
    assert_eq!(prompt_of(&request), block);
    // The context goes before the text taken out of the PDF.
    let request = received(MESSAGES, &messages(source, Some("From finance."))).await;
    assert_eq!(
        prompt_of(&request),
        "--- File: report.pdf ---\nFrom finance.\n\nQuarterly figures\n--- End of file ---"
    );

    let responses = json!({"model": "mock", "input": [{"role": "user", "content": [
        {"type": "input_file", "filename": "report.pdf",
         "file_data": data_url("application/pdf", &bytes)}]}]});
    let request = received(RESPONSES, &responses.to_string()).await;
    assert_eq!(prompt_of(&request), block);
}

#[tokio::test]
async fn the_pdfs_of_one_request_share_their_text_budget() {
    let long = "x".repeat((4 << 20) - 1024);
    let url = data_url("application/pdf", &pdf(Some(long.as_str())));
    let chat = json!({"model": "mock", "messages": [{"role": "user", "content":
        (0..5).map(|_| json!({"type": "file", "file": {
            "filename": "a.pdf", "file_data": url.clone()}})).collect::<Vec<_>>()}]});
    let (status, param, message) = refusal(CHAT, chat).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
    assert_eq!(param, "messages[0].content[4].file", "{message}");
    assert!(message.contains("one request") && message.contains("together"), "{message}");

    // The Messages route reads a document with context while it converts the
    // request, so its shared budget must cover that read too.
    let messages = json!({"model": "mock", "max_tokens": 16, "messages": [{"role": "user",
        "content": (0..5).map(|_| json!({"type": "document", "context": "before",
            "source": {"type": "base64", "media_type": "application/pdf",
                "data": url.strip_prefix("data:application/pdf;base64,").unwrap()}}))
            .collect::<Vec<_>>()}]});
    let (status, _, message) = refusal(MESSAGES, messages).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
    assert!(message.contains("one request") && message.contains("together"), "{message}");
}

#[tokio::test]
async fn a_pdf_that_gives_no_text_is_refused_by_name_on_every_route() {
    let scan = data_url("application/pdf", &pdf(None));
    let chat = json!({"model": "mock", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "x"}, {"type": "file", "file": {"file_data": scan.clone()}}]}]});
    let (status, param, message) = refusal(CHAT, chat).await;
    assert_eq!((status, param.as_str()), (StatusCode::BAD_REQUEST, "messages[0].content[1].file"));
    assert!(message.contains("no text layer"), "{message}");
    let messages = json!({"model": "mock", "max_tokens": 16, "messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
         "data": base64(&pdf(None))}}]}]});
    let (status, _, message) = refusal(MESSAGES, messages).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.contains("no text layer"), "{message}");
    let responses = json!({"model": "mock", "input": [{"role": "user", "content": [
        {"type": "input_file", "filename": "a.pdf", "file_data": scan}]}]});
    let (_, param, message) = refusal(RESPONSES, responses).await;
    assert!(param.contains("file"), "{param}");
    assert!(message.contains("no text layer"), "{message}");
}

#[tokio::test]
async fn what_is_not_text_is_refused_by_its_type_or_bytes_on_every_route() {
    let pdf = data_url("application/pdf", b"%PDF-1.7 ... not a document");
    let chat = |file: Value| {
        json!({"model": "mock", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "x"}, {"type": "file", "file": file}]}]})
    };
    // Bytes that are no PDF under its type: the part that carries them is named.
    let (status, param, message) = refusal(CHAT, chat(json!({"file_data": pdf}))).await;
    assert_eq!((status, param.as_str()), (StatusCode::BAD_REQUEST, "messages[0].content[1].file"));
    assert!(message.contains("the PDF cannot be read"), "{message}");
    // The first bytes say it is a PDF whatever the type says.
    let sniffed = json!({"file_data": data_url("application/octet-stream", b"%PDF-1.4 ...")});
    assert!(refusal(CHAT, chat(sniffed)).await.2.contains("PDF"));
    let svg = json!({"file_data": data_url("image/svg+xml", b"<svg/>")});
    assert!(refusal(CHAT, chat(svg)).await.2.contains("image/svg+xml"));
    // Files that are kept by the server, and what is no file.
    let (_, param, message) = refusal(CHAT, chat(json!({"file_id": "file-1"}))).await;
    assert_eq!(param, "messages[0].content[1].file.file_id");
    assert!(message.contains("not kept"), "{message}");
    let (_, param, _) = refusal(CHAT, chat(json!({"file_data": 5}))).await;
    assert!(param.contains("file_data"), "{param}");
    let (_, _, message) = refusal(CHAT, chat(json!({"file_data": "x", "extra": 1}))).await;
    assert!(message.contains("extra"), "{message}");
    let image = data_url("image/png", b"x");
    assert!(refusal(CHAT, chat(json!({"file_data": image}))).await.2.contains("image/png"));
    let binary = data_url("text/plain", &[0, 159, 146, 150]);
    assert!(refusal(CHAT, chat(json!({"file_data": binary}))).await.2.contains("zero bytes"));

    // Messages (its errors have Anthropic's shape, which has no `param`: the
    // part is in the message): a PDF, a URL, citations.
    let user = |block: Value| json!({"model": "mock", "max_tokens": 16, "messages": [{"role": "user", "content": [block]}]});
    let (status, _, message) = refusal(
        MESSAGES,
        user(json!({"type": "document", "source":
            {"type": "base64", "media_type": "application/pdf", "data": base64(b"%PDF-1.4")}})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.contains("content[0].file") && message.contains("PDF"), "{message}");
    let (_, _, message) = refusal(
        MESSAGES,
        user(json!({"type": "document", "source": {"type": "url", "url": "https://a/b.pdf"}})),
    )
    .await;
    assert!(message.contains("content[0].source"), "{message}");
    assert!(message.contains("not fetched from URLs"), "{message}");
    let (_, _, message) = refusal(
        MESSAGES,
        user(json!({"type": "document", "citations": {"enabled": true},
            "source": {"type": "text", "media_type": "text/plain", "data": "x"}})),
    )
    .await;
    assert!(message.contains("content[0].citations"), "{message}");

    // Responses: a file kept by id, one at a URL, a PDF.
    let part =
        |part: Value| json!({"model": "mock", "input": [{"role": "user", "content": [part]}]});
    let (_, param, message) =
        refusal(RESPONSES, part(json!({"type": "input_file", "file_id": "f"}))).await;
    assert_eq!(param, "input[0].content[0]");
    assert!(message.contains("not kept"), "{message}");
    let (_, _, message) =
        refusal(RESPONSES, part(json!({"type": "input_file", "file_url": "https://a/b.txt"})))
            .await;
    assert!(message.contains("not fetched from URLs"), "{message}");
    let (_, param, message) = refusal(
        RESPONSES,
        part(json!({"type": "input_file", "filename": "a.pdf", "file_data": pdf})),
    )
    .await;
    assert!(param.contains("file"), "{param}");
    assert!(message.contains("PDF"), "{message}");
}
