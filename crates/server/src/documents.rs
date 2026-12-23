//! Documents in requests: the text of a file, put into the prompt where the part
//! that carries it stands (where an image stands, for an image).
//!
//! The three routes take a document in the way of their own API, and each
//! writes it as the part of a chat message that the chat route reads
//! (`{"type": "file", "file": {"filename", "file_data"}}`, OpenAI's part of a
//! file given by its data):
//!
//! - chat: that part;
//! - Messages: a `document` block with a `source` of the type `text`, of the
//!   type `base64` with a media type of text, or of the type `content` with
//!   text blocks;
//! - Responses: an `input_file` part with `file_data` (and `filename`).
//!
//! What is read is text, or a PDF. Text is a media type of `text/...` or of a
//! format that is text (JSON, XML, YAML, TOML, JavaScript, ...), or no media
//! type that says otherwise, then if the bytes are UTF-8 without a zero byte.
//! The text of a PDF is taken out of its pages ([`pdf_text`]). The text goes
//! into the message as a block with the name of the file before it and a line
//! that ends it ([`block`]), as the web UI of llama.cpp writes the text files
//! it attaches (`--- File: name ---`), and so that a model can tell where a
//! document ends.
//!
//! A PDF is known by its media type or its first bytes, never by the name it
//! is given (a client may send the text it took out of `paper.pdf` under that
//! name, and that is read as text). A PDF without a text layer (a scan, or
//! pages of pictures) is refused by that name: nothing here recognizes
//! characters in a picture.
//!
//! A PDF is read in a process of its own ([`pdf_text`]): the parser meets
//! untrusted bytes, and the release build ends the process on a panic
//! (`panic = "abort"`), as it does on a stack that overflows. The server starts
//! its own image again as the reader ([`READER`], [`serve_reader`]), gives it
//! the bytes and takes back the text, so a file that makes the parser fail is
//! refused with the request's 400 while the server and its models stay up.
//! A document at a URL or by a file id is refused as an image is: the server
//! fetches nothing and keeps no files.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use crate::error::ApiError;

/// Whether the body of a request may carry a PDF, by its bytes before anything of it is read: a
/// PDF's media type, or the base64 of a PDF's first bytes. It is a guess, which says where a body
/// waits for its turn (`routes::read_apart`) and not how it is read. A text that quotes either is
/// taken for a PDF. A PDF is missed when its media type is written another way (in capitals, or
/// with `\u` escapes) and its first bytes are not at its start or are broken up.
pub(crate) fn may_have_pdf(body: &[u8]) -> bool {
    // JSON is UTF-8; what is not is refused when it is read.
    std::str::from_utf8(body).is_ok_and(|body| {
        ["JVBERi", PDF_MEDIA_TYPE, r"application\/pdf"].iter().any(|sign| body.contains(sign))
    })
}

/// The text of a document and its name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Document {
    pub name: Option<String>,
    pub text: String,
}

/// The longest name of a file that goes into the prompt.
const NAME_LONGEST: usize = 200;

/// The document a part of a request carries: `name` (the file's name, if the
/// request gives one) and `data`, a `data:` URL or base64 alone. `at` names the
/// part in an error. `budget` is the request's shared budget for PDFs.
pub(crate) fn read(
    at: &str,
    name: Option<&str>,
    data: &str,
    budget: &mut DocumentBudget,
) -> Result<Document, ApiError> {
    let refuse = |message: String| ApiError::invalid_param(at, format!("{at}: {message}"));
    if data.starts_with("http://") || data.starts_with("https://") {
        return Err(refuse(
            "documents are not fetched from URLs: send the document itself, as a data URL \
             (data:text/plain;base64,...)"
                .into(),
        ));
    }
    let (media, encoded) = match data.strip_prefix("data:") {
        Some(rest) => {
            let Some((head, encoded)) = rest.split_once(',') else {
                return Err(refuse("a data URL without a ',' before its data".into()));
            };
            let mut parts = head.split(';');
            let media = parts.next().unwrap_or_default().trim().to_ascii_lowercase();
            let mut base64 = false;
            for parameter in parts {
                let parameter = parameter.trim().to_ascii_lowercase();
                match parameter.as_str() {
                    "base64" => base64 = true,
                    other => match other.strip_prefix("charset=") {
                        Some("utf-8" | "utf8" | "us-ascii" | "ascii") => {}
                        Some(charset) => {
                            return Err(refuse(format!(
                                "the text is in the character set '{charset}': only UTF-8 is read"
                            )));
                        }
                        None => {}
                    },
                }
            }
            if !base64 {
                return Err(refuse("only base64 data URLs are read (data:...;base64,...)".into()));
            }
            (media, encoded)
        }
        None => (String::new(), data),
    };
    if !media.is_empty()
        && !is_text(&media)
        && media != "application/octet-stream"
        && media != PDF_MEDIA_TYPE
    {
        return Err(refuse(format!(
            "a document of the type '{media}' is not read: only text and PDF are"
        )));
    }
    let bytes = crate::base64::decode_lenient(encoded)
        .ok_or_else(|| refuse("the base64 of the document does not decode".into()))?;
    if media == PDF_MEDIA_TYPE || bytes.starts_with(PDF_MAGIC) {
        let text = pdf_text(&bytes, budget).map_err(refuse)?;
        return Ok(Document { name: name.map(clean_name).filter(|name| !name.is_empty()), text });
    }
    if bytes.contains(&0) {
        return Err(refuse("the document is not text (it has zero bytes)".into()));
    }
    let text =
        String::from_utf8(bytes).map_err(|_| refuse("the document is not UTF-8 text".into()))?;
    let text =
        if text.starts_with('\u{feff}') { text['\u{feff}'.len_utf8()..].to_owned() } else { text };
    Ok(Document { name: name.map(clean_name).filter(|name| !name.is_empty()), text })
}

/// The media type of a PDF.
const PDF_MEDIA_TYPE: &str = "application/pdf";

/// What a PDF begins with.
const PDF_MAGIC: &[u8] = b"%PDF-";

/// The most pages a PDF may have.
const MAX_PDF_PAGES: usize = 4096;
/// The most text bytes one PDF may give.
const MAX_PDF_TEXT: usize = 4 << 20;
/// The most bytes one PDF may decompress from its page content and font
/// streams together, both when measuring a page and when extracting its text.
const MAX_PDF_DECOMPRESSED: usize = 4 * MAX_PDF_TEXT;
/// The most text bytes the PDFs of one request may give together.
const MAX_REQUEST_PDF_TEXT: usize = 4 * MAX_PDF_TEXT;
/// The most bytes the PDFs of one request may decompress from their page
/// content and font streams together.
const MAX_REQUEST_PDF_DECOMPRESSED: usize = 4 * MAX_PDF_DECOMPRESSED;

/// The PDF work one request has done so far, shared across its file parts.
#[derive(Debug, Default)]
pub(crate) struct DocumentBudget {
    text: usize,
    decompressed: usize,
}

impl DocumentBudget {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn remaining_decompressed(&self) -> usize {
        MAX_REQUEST_PDF_DECOMPRESSED.saturating_sub(self.decompressed)
    }

    fn charge_decompressed(&mut self, bytes: usize) -> Result<(), String> {
        let total =
            self.decompressed.checked_add(bytes).ok_or_else(too_much_decompressed_in_request)?;
        if total > MAX_REQUEST_PDF_DECOMPRESSED {
            return Err(too_much_decompressed_in_request());
        }
        self.decompressed = total;
        Ok(())
    }

    fn charge_text(&mut self, bytes: usize) -> Result<(), String> {
        let total = self.text.checked_add(bytes).ok_or_else(too_much_text_in_request)?;
        if total > MAX_REQUEST_PDF_TEXT {
            return Err(too_much_text_in_request());
        }
        self.text = total;
        Ok(())
    }
}

fn too_decompressed() -> String {
    format!(
        "the content of the PDF is longer than {MAX_PDF_DECOMPRESSED} bytes when \
         decompressed; send less of it instead"
    )
}

fn too_much_decompressed_in_request() -> String {
    format!(
        "the PDFs of one request may decompress at most {MAX_REQUEST_PDF_DECOMPRESSED} bytes \
         together; send less of them instead"
    )
}

fn too_much_text_in_request() -> String {
    format!(
        "the PDFs of one request may give at most {MAX_REQUEST_PDF_TEXT} bytes of text \
         together; send less of them instead"
    )
}

/// The variable of the environment that starts the server's image as the
/// reader of a PDF ([`serve_reader`]) instead of a server. Its value is what
/// the request's PDFs used of its budget before this one: the bytes of text and
/// the bytes decompressed, apart by a space.
pub const READER: &str = "ARES_READ_PDF";

/// How long the reader may take for one PDF before it is stopped and the PDF
/// refused: a parser that loops on a file is a refusal too.
const READER_PATIENCE: Duration = Duration::from_secs(60);

/// The most address space the reader may take (`RLIMIT_AS`): what lopdf builds
/// of a file it is given stays far below it ([`MAX_PDF_DECOMPRESSED`] bounds
/// the streams), and a file that would take more ends the reader, not the
/// machine's memory that the server's models hold.
const READER_ADDRESS_SPACE: u64 = 8 << 30;

/// The program that reads PDFs: the server's own image (`/proc/self/exe`), set
/// at its start ([`read_pdfs_with`]).
static READER_PROGRAM: OnceLock<PathBuf> = OnceLock::new();

/// Names the program that reads the PDFs of requests: an image of this server,
/// which [`serve_reader`] runs when [`READER`] is set. The server sets it to
/// itself at its start; a test that serves the routes in its own process names
/// the `ares` binary. Without it a PDF is refused (outside the unit tests of
/// this crate, which read it here).
pub fn read_pdfs_with(program: PathBuf) {
    let _ = READER_PROGRAM.set(program);
}

/// The reader of a PDF, in the process the server started for it
/// ([`READER`]): the PDF on standard input, the budget of the request in the
/// variable, and on standard output `ok <text bytes> <decompressed bytes>` and
/// the text, or `no` and the reason, on the line after. It takes at most
/// 8 GiB of address space (`READER_ADDRESS_SPACE`). A panic or an abort of the
/// parser ends this process and nothing else, and leaves no core dump.
pub fn serve_reader(budget: &str) -> ExitCode {
    if let Err(error) = bound_reader() {
        eprintln!("the reader cannot be bounded: {error}");
        return ExitCode::from(2);
    }
    let used = budget.split_once(' ').and_then(|(text, decompressed)| {
        Some(DocumentBudget { text: text.parse().ok()?, decompressed: decompressed.parse().ok()? })
    });
    let Some(mut budget) = used else {
        eprintln!("{READER}={budget}: not the bytes of text and decompressed");
        return ExitCode::from(2);
    };
    let mut bytes = Vec::new();
    if let Err(error) = std::io::stdin().lock().read_to_end(&mut bytes) {
        eprintln!("the PDF could not be read from standard input: {error}");
        return ExitCode::from(2);
    }
    let answer = match pdf_text_here(&bytes, &mut budget) {
        Ok(text) => format!("ok {} {}\n{text}", budget.text, budget.decompressed),
        Err(why) => format!("no\n{why}"),
    };
    let mut out = std::io::stdout().lock();
    if out.write_all(answer.as_bytes()).and_then(|()| out.flush()).is_err() {
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

/// Bounds the reader's own process before it meets the PDF: at most
/// [`READER_ADDRESS_SPACE`] of address space, and no core dump when the parser
/// fails. The release build aborts on a panic, so every PDF that breaks the
/// parser ends the reader with a signal that dumps core; a client that sends
/// such files again and again would have the machine's core handler
/// (systemd-coredump) store a core of a process named `ares` each time, and
/// list it beside real crashes of the server. A core size of 0 keeps the core
/// from being written; a process that may not be dumped is not handed to the
/// core handler at all (with the size alone, systemd-coredump still logs
/// every crash).
fn bound_reader() -> std::io::Result<()> {
    let check = |done: libc::c_int| {
        if done == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    };
    let memory = libc::rlimit { rlim_cur: READER_ADDRESS_SPACE, rlim_max: READER_ADDRESS_SPACE };
    let core = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // The arguments of `prctl` are read as unsigned longs.
    let no: libc::c_ulong = 0;
    // SAFETY: calls with valid pointers to limits of this process, and a `prctl`
    // that takes no pointer.
    unsafe {
        check(libc::setrlimit(libc::RLIMIT_CORE, &core))?;
        check(libc::prctl(libc::PR_SET_DUMPABLE, no, no, no, no))?;
        check(libc::setrlimit(libc::RLIMIT_AS, &memory))
    }
}

/// The text of the pages of a PDF ([`pdf_text_here`]), read in a process of
/// its own: the program [`read_pdfs_with`] names, started with [`READER`]. A
/// reader that fails (a panic, an abort, a stack that overflowed, more memory
/// than [`READER_ADDRESS_SPACE`]) or takes longer than [`READER_PATIENCE`]
/// refuses the document; the request ends with a 400 and the server runs on.
fn pdf_text(bytes: &[u8], budget: &mut DocumentBudget) -> Result<String, String> {
    let Some(program) = READER_PROGRAM.get() else {
        if cfg!(test) {
            // The unit tests of this crate have no `ares` binary to start.
            return pdf_text_here(bytes, budget);
        }
        return Err("this server reads no PDFs: send the text of the document instead".into());
    };
    let mut command = Command::new(program);
    command.env(READER, format!("{} {}", budget.text, budget.decompressed));
    read_with(command, READER_PATIENCE, bytes, budget)
}

/// Runs `command` as the reader of the PDF `bytes` ([`serve_reader`]), stopped after
/// `patience`, and charges `budget` with what it read.
fn read_with(
    mut command: Command,
    patience: Duration,
    bytes: &[u8],
    budget: &mut DocumentBudget,
) -> Result<String, String> {
    let failed = |why: &dyn std::fmt::Display| {
        tracing::warn!("the reader of a PDF failed: {why}");
        unreadable(&"the reader failed on it")
    };
    // No code runs between the fork and the exec (the reader bounds its own memory), so the
    // child is spawned without a copy of the page tables of the server, which maps the model
    // and pins much of the RAM (`posix_spawn`).
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|error| failed(&format!("not started: {error}")))?;
    let (mut stdin, mut stdout, mut stderr) = (
        child.stdin.take().expect("piped"),
        child.stdout.take().expect("piped"),
        child.stderr.take().expect("piped"),
    );
    // The bytes go in, and the answer and the reader's last words come out, at
    // once: a pipe holds only so much.
    let (answer, error) = std::thread::scope(|scope| {
        let input = scope.spawn(move || {
            let _ = stdin.write_all(bytes);
        });
        let words = scope.spawn(move || {
            let mut words = Vec::new();
            let _ = stderr.by_ref().take(64 << 10).read_to_end(&mut words);
            words
        });
        let (sender, answer) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let mut answer = Vec::new();
            let read = stdout.read_to_end(&mut answer).map(|_| answer);
            let _ = sender.send(read);
        });
        let answer = match answer.recv_timeout(patience) {
            Ok(answer) => Some(answer),
            Err(_) => {
                // The reader by its own process id; its pipes close with it.
                let _ = child.kill();
                None
            }
        };
        let _ = input.join();
        (answer, words.join().unwrap_or_default())
    });
    let status = child.wait().map_err(|error| failed(&error))?;
    let Some(answer) = answer else {
        tracing::warn!("the reader of a PDF took longer than {patience:?} and was stopped");
        return Err(unreadable(&format!(
            "reading it took longer than {} seconds",
            patience.as_secs_f64()
        )));
    };
    let words = String::from_utf8_lossy(&error);
    let words = words.lines().find(|line| !line.trim().is_empty()).unwrap_or("").trim();
    let answer = answer.map_err(|error| failed(&error))?;
    if !status.success() {
        return Err(failed(&format!("{status}: {words}")));
    }
    let answer = String::from_utf8(answer).map_err(|_| failed(&"its answer is not UTF-8"))?;
    let (head, text) = answer.split_once('\n').unwrap_or((answer.as_str(), ""));
    if head == "no" {
        return Err(text.to_owned());
    }
    let used = head.strip_prefix("ok ").and_then(|used| {
        let (text, decompressed) = used.split_once(' ')?;
        Some((text.parse::<usize>().ok()?, decompressed.parse::<usize>().ok()?))
    });
    let Some((text_used, decompressed_used)) = used else {
        return Err(failed(&format!("its answer begins '{head}'")));
    };
    // The reader charged the request's budget as the parse here would have.
    budget.charge_text(text_used.saturating_sub(budget.text))?;
    budget.charge_decompressed(decompressed_used.saturating_sub(budget.decompressed))?;
    Ok(text.to_owned())
}

/// Why a PDF cannot be read, as the client is told.
fn unreadable(why: &dyn std::fmt::Display) -> String {
    format!("the PDF cannot be read ({why}); send the text of the document instead")
}

/// The text of the pages of a PDF, in the order of the pages, the text of a
/// page apart from the one of the next by a blank line. Why not, as a message
/// for the client, when the file cannot be read, is encrypted, or has no text
/// layer.
///
/// The text is what the pages show with their fonts' own encodings: lines come
/// out as the file's text operators place them, and tables and columns are not
/// laid out again. A PDF is refused when it has more than [`MAX_PDF_PAGES`]
/// pages, its text is longer than [`MAX_PDF_TEXT`] bytes, or its page content
/// and font streams decompress past [`MAX_PDF_DECOMPRESSED`] bytes. A parser
/// meets untrusted bytes here: the server runs this in a process of its own
/// ([`pdf_text`]).
fn pdf_text_here(bytes: &[u8], budget: &mut DocumentBudget) -> Result<String, String> {
    let read = (|| {
        // While loading, lopdf bounds each object and cross-reference stream
        // separately; the page content and font streams share the budget below.
        let options = lopdf::LoadOptions::with_max_decompressed_size(MAX_PDF_DECOMPRESSED);
        let document =
            lopdf::Document::load_mem_with_options(bytes, options).map_err(|e| match e {
                lopdf::Error::Decryption(_) | lopdf::Error::InvalidPassword => {
                    "a PDF with a password is not read".to_owned()
                }
                lopdf::Error::Decompress(lopdf::DecompressError::MemoryLimitExceeded {
                    ..
                }) => too_decompressed(),
                other => unreadable(&other),
            })?;
        if document.is_encrypted() {
            return Err("a PDF with a password is not read".to_owned());
        }
        let page_numbers = document.get_pages();
        if page_numbers.len() > MAX_PDF_PAGES {
            return Err(format!(
                "the PDF has {} pages, more than the {MAX_PDF_PAGES} this server reads; send \
                 the text of the document instead",
                page_numbers.len()
            ));
        }
        let mut pages = Vec::new();
        let mut failed = 0usize;
        let mut total = 0usize;
        let mut decompressed = 0usize;
        for (number, page_id) in &page_numbers {
            let document_left = MAX_PDF_DECOMPRESSED.saturating_sub(decompressed);
            let request_left = budget.remaining_decompressed();
            let left = document_left.min(request_left);
            if left == 0 {
                return Err(if request_left <= document_left {
                    too_much_decompressed_in_request()
                } else {
                    too_decompressed()
                });
            }
            let fonts = match document.get_page_fonts(*page_id) {
                Ok(fonts) => fonts,
                Err(_) => {
                    failed += 1;
                    continue;
                }
            };
            // Measure the page's content and its font streams first, reserving
            // room for extracting the page below. The content measurement is
            // capped at half the remaining budget so a single bomb page cannot
            // spend it all before it is refused.
            let size = match document.get_page_content_with_limit(*page_id, left / 2) {
                Ok(content) => content.len(),
                Err(lopdf::Error::Decompress(lopdf::DecompressError::MemoryLimitExceeded {
                    ..
                })) => {
                    return Err(if request_left <= document_left {
                        too_much_decompressed_in_request()
                    } else {
                        too_decompressed()
                    });
                }
                Err(_) => {
                    failed += 1;
                    continue;
                }
            };
            let content_charge = size.saturating_mul(2);
            if content_charge > left {
                return Err(if request_left <= document_left {
                    too_much_decompressed_in_request()
                } else {
                    too_decompressed()
                });
            }
            // A page decodes its content once to be measured and once to be
            // extracted. Each font's ToUnicode stream is decoded once to be
            // measured and up to twice while extracting it, because a simple
            // font may look it up through both its CMap and its encoding.
            let mut font_bytes = 0usize;
            let mut malformed = 0usize;
            let mut largest = size;
            for font in fonts.values() {
                let Ok(object) = font.get_deref(b"ToUnicode", &document) else { continue };
                let Ok(stream) = object.as_stream() else { continue };
                let used = content_charge
                    .saturating_add(font_bytes.saturating_mul(3))
                    .saturating_add(malformed.saturating_mul(largest.saturating_mul(3)));
                let available = left.saturating_sub(used);
                let limit = available / 3;
                match stream.get_plain_content_with_limit(limit) {
                    Ok(content) => {
                        font_bytes = font_bytes.saturating_add(content.len());
                        largest = largest.max(content.len());
                    }
                    Err(lopdf::Error::Decompress(
                        lopdf::DecompressError::MemoryLimitExceeded { .. },
                    )) => {
                        return Err(if request_left <= document_left {
                            too_much_decompressed_in_request()
                        } else {
                            too_decompressed()
                        });
                    }
                    Err(_) => {
                        if limit == 0 {
                            return Err(if request_left <= document_left {
                                too_much_decompressed_in_request()
                            } else {
                                too_decompressed()
                            });
                        }
                        // The stream is malformed. Reserve room for its probe
                        // and for extraction reading it again.
                        malformed += 1;
                        largest = largest.max(limit);
                    }
                }
                let charge = content_charge
                    .saturating_add(font_bytes.saturating_mul(3))
                    .saturating_add(malformed.saturating_mul(largest.saturating_mul(3)));
                if charge > left {
                    return Err(if request_left <= document_left {
                        too_much_decompressed_in_request()
                    } else {
                        too_decompressed()
                    });
                }
            }
            let charge = content_charge
                .saturating_add(font_bytes.saturating_mul(3))
                .saturating_add(malformed.saturating_mul(largest.saturating_mul(3)));
            if charge > left {
                return Err(if request_left <= document_left {
                    too_much_decompressed_in_request()
                } else {
                    too_decompressed()
                });
            }
            budget.charge_decompressed(charge)?;
            decompressed += charge;
            let limit = largest.max(1);
            let mut page = String::new();
            for chunk in document.extract_text_chunks_with_limit(&[*number], limit) {
                match chunk {
                    Ok(text) => {
                        total = total.saturating_add(text.len());
                        if total > MAX_PDF_TEXT {
                            return Err(format!(
                                "the text of the PDF is longer than {MAX_PDF_TEXT} bytes; send \
                                 less of it instead"
                            ));
                        }
                        budget.charge_text(text.len())?;
                        page.push_str(&text);
                    }
                    Err(lopdf::Error::Decompress(
                        lopdf::DecompressError::MemoryLimitExceeded { .. },
                    )) => return Err(too_decompressed()),
                    Err(_) => failed += 1,
                }
            }
            let page = page.trim();
            if !page.is_empty() {
                pages.push(page.to_owned());
            }
        }
        Ok((pages, failed))
    })();
    let (pages, failed) = read?;
    if pages.is_empty() {
        return Err(if failed > 0 {
            unreadable(&format!("the text of {failed} parts of its pages could not be decoded"))
        } else {
            "the PDF has no text layer (a scan or pictures of pages): its characters are not \
             recognized, so send the text of the document instead"
                .to_owned()
        });
    }
    Ok(pages.join("\n\n"))
}

/// Whether a media type (without its parameters) is text.
fn is_text(media: &str) -> bool {
    if media.starts_with("text/") {
        return true;
    }
    let (_, subtype) = media.split_once('/').unwrap_or_default();
    media.starts_with("application/")
        && (matches!(
            subtype,
            "json"
                | "xml"
                | "yaml"
                | "x-yaml"
                | "toml"
                | "javascript"
                | "x-javascript"
                | "typescript"
                | "x-typescript"
                | "x-sh"
                | "x-shellscript"
                | "sql"
                | "x-ndjson"
                | "ndjson"
                | "csv"
                | "x-csv"
                | "x-latex"
                | "x-tex"
        ) || subtype.ends_with("+json")
            || subtype.ends_with("+xml")
            || subtype.ends_with("+yaml"))
}

/// The name of a file as it goes into the prompt: without the folders before
/// it, on one line, not longer than [`NAME_LONGEST`].
fn clean_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let line: String =
        base.chars().map(|c| if c.is_control() { ' ' } else { c }).collect::<String>();
    line.trim().chars().take(NAME_LONGEST).collect()
}

/// A document as the prompt has it: its name, its text, and the line that ends
/// it.
pub(crate) fn block(document: &Document) -> String {
    let name = document.name.as_deref().unwrap_or("document");
    let mut block = format!("--- File: {name} ---\n{}", document.text);
    if !block.ends_with('\n') {
        block.push('\n');
    }
    block.push_str("--- End of file ---");
    block
}

/// Writes `block` after the text of a message, as a block of its own.
pub(crate) fn push_block(text: &mut String, block: &str) {
    if !text.is_empty() {
        let newlines = text.chars().rev().take_while(|c| *c == '\n').count();
        for _ in newlines..2 {
            text.push('\n');
        }
    }
    text.push_str(block);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(at: &str, name: Option<&str>, data: &str) -> Result<Document, ApiError> {
        super::read(at, name, data, &mut DocumentBudget::new())
    }

    fn data(media: &str, text: &[u8]) -> String {
        let mut url = format!("data:{media};base64,");
        crate::base64::encode(text, &mut url);
        url
    }

    fn refused(name: Option<&str>, data: &str) -> String {
        read("messages[0].content[1].file", name, data).unwrap_err().message
    }

    #[test]
    fn text_is_read_from_a_data_url_or_from_base64_alone() {
        let url = data("text/plain", b"hello\nworld\n");
        let document = read("at", Some("notes.txt"), &url).unwrap();
        assert_eq!(
            document,
            Document { name: Some("notes.txt".into()), text: "hello\nworld\n".into() }
        );
        let mut bare = String::new();
        crate::base64::encode(b"no type", &mut bare);
        assert_eq!(read("at", None, &bare).unwrap().text, "no type");
        // The formats that are text, with parameters and in any case.
        for media in [
            "text/markdown",
            "text/csv;charset=utf-8",
            "TEXT/HTML",
            "application/json",
            "application/ld+json",
            "application/vnd.api+json",
            "application/xml",
            "application/x-yaml",
            "application/octet-stream",
        ] {
            assert!(read("at", None, &data(media, b"{}")).is_ok(), "{media}");
        }
        // A byte order mark is not part of the text.
        let with_mark = data("text/plain", b"\xef\xbb\xbfabc");
        assert_eq!(read("at", None, &with_mark).unwrap().text, "abc");
        assert_eq!(read("at", None, &data("text/plain", b"")).unwrap().text, "");
    }

    /// A PDF with one page for each of `pages`: the page's lines are shown in
    /// Courier, one text operator for each. A page of `None` has a drawn
    /// rectangle and no text, as the page of a scan has a picture.
    pub(crate) fn pdf(pages: &[Option<&[&str]>]) -> Vec<u8> {
        use lopdf::content::{Content, Operation};
        use lopdf::{Document, Object, Stream, dictionary};
        let mut document = Document::with_version("1.5");
        let pages_id = document.new_object_id();
        let font = document.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Courier",
        });
        let resources = document.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font },
        });
        let mut kids = Vec::new();
        for lines in pages {
            let mut operations = Vec::new();
            match lines {
                Some(lines) => {
                    operations.push(Operation::new("BT", vec![]));
                    operations.push(Operation::new("Tf", vec!["F1".into(), 12.into()]));
                    operations.push(Operation::new("Td", vec![50.into(), 700.into()]));
                    for (at, line) in lines.iter().enumerate() {
                        if at > 0 {
                            operations.push(Operation::new("Td", vec![0.into(), (-14).into()]));
                        }
                        operations.push(Operation::new("Tj", vec![Object::string_literal(*line)]));
                    }
                    operations.push(Operation::new("ET", vec![]));
                }
                None => operations
                    .push(Operation::new("re", vec![10.into(), 10.into(), 200.into(), 200.into()])),
            }
            let content = Content { operations };
            let content =
                document.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
            kids.push(
                document
                    .add_object(dictionary! {
                        "Type" => "Page", "Parent" => pages_id, "Contents" => content,
                    })
                    .into(),
            );
        }
        document.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => kids,
                "Resources" => resources,
                "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            }),
        );
        let catalog = document.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        document.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        document.save_to(&mut bytes).unwrap();
        bytes
    }

    /// A PDF with one page for each of `contents`, each page's content stream
    /// being the one given.
    fn pdf_with_streams(contents: Vec<lopdf::Stream>) -> Vec<u8> {
        use lopdf::{Document, Object, dictionary};
        let mut document = Document::with_version("1.5");
        let pages_id = document.new_object_id();
        let font = document.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Courier",
        });
        let resources = document.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font },
        });
        let mut kids = Vec::new();
        for stream in contents {
            let content = document.add_object(stream);
            kids.push(
                document
                    .add_object(dictionary! {
                        "Type" => "Page", "Parent" => pages_id, "Contents" => content,
                    })
                    .into(),
            );
        }
        document.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => kids,
                "Resources" => resources,
                "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            }),
        );
        let catalog = document.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        document.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        document.save_to(&mut bytes).unwrap();
        bytes
    }

    fn compressed_stream(content: Vec<u8>) -> lopdf::Stream {
        let mut stream = lopdf::Stream::new(lopdf::dictionary! {}, content);
        stream.compress().unwrap();
        stream
    }

    /// A PDF whose pages share one font with `cmap` as its `/ToUnicode`
    /// stream, listed under `aliases` font names in the page resources.
    fn pdf_with_shared_font(cmap: lopdf::Stream, pages: usize, aliases: usize) -> Vec<u8> {
        use lopdf::{Dictionary, Document, Object, dictionary};
        let mut document = Document::with_version("1.5");
        let pages_id = document.new_object_id();
        let to_unicode = document.add_object(cmap);
        let font = document.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Courier",
            "ToUnicode" => to_unicode,
        });
        let mut fonts = Dictionary::new();
        for i in 0..aliases {
            fonts.set(format!("F{}", i + 1).into_bytes(), Object::Reference(font));
        }
        let resources = document.add_object(dictionary! { "Font" => fonts });
        let content = document.add_object(text_stream("x"));
        let mut kids = Vec::new();
        for _ in 0..pages {
            kids.push(
                document
                    .add_object(dictionary! {
                        "Type" => "Page", "Parent" => pages_id, "Contents" => content,
                        "Resources" => resources,
                    })
                    .into(),
            );
        }
        document.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => kids,
                "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            }),
        );
        let catalog = document.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        document.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        document.save_to(&mut bytes).unwrap();
        bytes
    }

    fn text_stream(text: &str) -> lopdf::Stream {
        use lopdf::content::{Content, Operation};
        use lopdf::{Object, Stream, dictionary};
        let operations = vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Tj", vec![Object::string_literal(text)]),
            Operation::new("ET", vec![]),
        ];
        Stream::new(dictionary! {}, Content { operations }.encode().unwrap())
    }

    #[test]
    fn the_text_of_a_pdf_is_read_page_by_page() {
        let bytes = pdf(&[Some(&["First page", "second line"]), None, Some(&["Third page"])]);
        assert!(bytes.starts_with(b"%PDF-"));
        let document = read("at", Some("paper.pdf"), &data("application/pdf", &bytes)).unwrap();
        // The page without text is left out; pages stand apart by a blank line.
        assert_eq!(document.name.as_deref(), Some("paper.pdf"));
        assert!(document.text.contains("First page"), "{:?}", document.text);
        assert!(document.text.contains("second line"), "{:?}", document.text);
        let (first, third) =
            (document.text.find("First page").unwrap(), document.text.find("Third page").unwrap());
        assert!(first < third && document.text[first..third].contains("\n\n"), "{document:?}");
        assert_eq!(document.text.matches("\n\n").count(), 1, "{:?}", document.text);

        // Its first bytes say it is a PDF whatever the type says, or none.
        for media in ["application/octet-stream", "text/plain", ""] {
            let url = if media.is_empty() {
                let mut bare = String::new();
                crate::base64::encode(&bytes, &mut bare);
                bare
            } else {
                data(media, &bytes)
            };
            assert_eq!(read("at", None, &url).unwrap().text, document.text, "{media:?}");
        }
        // As a block of the prompt, like any document.
        assert!(block(&document).starts_with("--- File: paper.pdf ---\nFirst page"));
    }

    #[test]
    fn a_pdf_that_cannot_give_text_is_refused_by_what_it_lacks() {
        // Pages that only draw: a scan, with no text layer.
        let scan = refused(Some("scan.pdf"), &data("application/pdf", &pdf(&[None, None])));
        assert!(scan.contains("no text layer"), "{scan}");
        assert!(scan.starts_with("messages[0].content[1].file: "), "{scan}");
        // A PDF with no page at all.
        let empty = refused(None, &data("application/pdf", &pdf(&[])));
        assert!(empty.contains("no text layer"), "{empty}");
        // Bytes that are not a PDF under its type, and a PDF cut short.
        let broken = refused(None, &data("application/pdf", b"%PDF-1.7 not a document"));
        assert!(broken.contains("the PDF cannot be read"), "{broken}");
        let whole = pdf(&[Some(&["text"])]);
        let cut = refused(None, &data("application/pdf", &whole[..whole.len() / 2]));
        assert!(cut.contains("PDF"), "{cut}");
        // A PDF that asks for a password to open.
        let mut locked = lopdf::Document::load_mem(&whole).unwrap();
        let id = lopdf::Object::string_literal("0123456789abcdef");
        locked.trailer.set("ID", vec![id.clone(), id]);
        let version = lopdf::EncryptionVersion::V1 {
            document: &locked,
            owner_password: "owner",
            user_password: "user",
            permissions: lopdf::Permissions::all(),
        };
        let state = lopdf::EncryptionState::try_from(version).unwrap();
        locked.encrypt(&state).unwrap();
        let mut bytes = Vec::new();
        locked.save_to(&mut bytes).unwrap();
        let locked = refused(None, &data("application/pdf", &bytes));
        assert!(locked.contains("password"), "{locked}");
        let sniffed = refused(None, &data("application/octet-stream", b"%PDF-1.4 ..."));
        assert!(sniffed.contains("the PDF cannot be read"), "{sniffed}");
    }

    #[test]
    fn a_pdf_with_too_much_text_is_refused() {
        let long = "x".repeat(MAX_PDF_TEXT + 1);
        let bytes = pdf(&[Some(&[long.as_str()])]);
        let said = refused(None, &data("application/pdf", &bytes));
        assert!(said.contains("longer than"), "{said}");
        assert!(said.starts_with("messages[0].content[1].file: "), "{said}");
    }

    #[test]
    fn a_pdf_with_too_many_pages_is_refused() {
        let pages: Vec<Option<&[&str]>> = vec![None; MAX_PDF_PAGES + 1];
        let bytes = pdf(&pages);
        let said = refused(None, &data("application/pdf", &bytes));
        assert!(said.contains("4097 pages") && said.contains("4096"), "{said}");
    }

    #[test]
    fn a_pdf_that_inflates_too_much_is_refused_before_the_next_page() {
        let bomb = compressed_stream(vec![b' '; MAX_PDF_DECOMPRESSED + 1]);
        let bytes = pdf_with_streams(vec![bomb, text_stream("after the bomb")]);
        let said = refused(None, &data("application/pdf", &bytes));
        assert!(said.contains("when decompressed"), "{said}");
    }

    #[test]
    fn decompressed_content_is_bounded_across_pages() {
        let first = compressed_stream(vec![b' '; MAX_PDF_DECOMPRESSED / 2 - 64]);
        let second = text_stream(&"x".repeat(500));
        let bytes = pdf_with_streams(vec![first, second]);
        let said = refused(None, &data("application/pdf", &bytes));
        assert!(said.contains("when decompressed"), "{said}");
    }

    #[test]
    fn font_stream_decompression_is_charged_across_pages() {
        let cmap = compressed_stream(vec![b' '; MAX_PDF_DECOMPRESSED / 8]);
        let bytes = pdf_with_shared_font(cmap, 3, 1);
        let said = refused(None, &data("application/pdf", &bytes));
        assert!(said.contains("when decompressed"), "{said}");
    }

    #[test]
    fn font_stream_decompression_is_charged_for_aliases_on_one_page() {
        let cmap = compressed_stream(vec![b' '; MAX_PDF_DECOMPRESSED / 8]);
        let bytes = pdf_with_shared_font(cmap, 1, 4);
        let said = refused(None, &data("application/pdf", &bytes));
        assert!(said.contains("when decompressed"), "{said}");
    }

    #[test]
    fn the_pdfs_of_one_request_share_their_budget() {
        let long = "x".repeat(MAX_PDF_TEXT - 1024);
        let bytes = pdf(&[Some(&[long.as_str()])]);
        let url = data("application/pdf", &bytes);
        let mut budget = DocumentBudget::new();
        for _ in 0..4 {
            assert!(super::read("at", None, &url, &mut budget).is_ok());
        }
        let said = super::read("at", None, &url, &mut budget).unwrap_err().message;
        assert!(said.contains("one request") && said.contains("together"), "{said}");

        let bytes = pdf(&[Some(&["x"])]);
        let url = data("application/pdf", &bytes);
        let mut budget = DocumentBudget::new();
        budget.charge_decompressed(MAX_REQUEST_PDF_DECOMPRESSED - 1).unwrap();
        let said = super::read("at", None, &url, &mut budget).unwrap_err().message;
        assert!(said.contains("one request") && said.contains("together"), "{said}");
    }

    #[test]
    fn what_is_not_text_is_refused_by_its_type_or_its_bytes() {
        // The name does not decide: text that a client took out of a PDF may
        // carry the PDF's name.
        let text = read("at", Some("Report.PDF"), &data("text/plain", b"extracted")).unwrap();
        assert_eq!(text, Document { name: Some("Report.PDF".into()), text: "extracted".into() });
        assert!(refused(None, &data("image/png", b"x")).contains("'image/png' is not read"));
        assert!(refused(None, &data("image/svg+xml", b"<svg/>")).contains("'image/svg+xml'"));
        assert!(refused(None, &data("application/zip", b"PK")).contains("application/zip"));
        assert!(refused(None, "https://example.org/a.txt").contains("not fetched from URLs"));
        assert!(refused(None, "data:text/plain,hello").contains("only base64"));
        assert!(refused(None, "data:text/plain;base64").contains("without a ','"));
        assert!(refused(None, "data:text/plain;charset=latin1;base64,aGk=").contains("latin1"));
        assert!(refused(None, &data("text/plain", b"a\0b")).contains("zero bytes"));
        assert!(refused(None, &data("text/plain", b"\xff\xfe")).contains("not UTF-8"));
        assert!(refused(None, "data:text/plain;base64,@@@").contains("does not decode"));
    }

    #[test]
    fn a_name_is_one_line_without_folders() {
        let url = data("text/plain", b"x");
        let name = |name: &str| read("at", Some(name), &url).unwrap().name;
        assert_eq!(name("a/b\\c.txt"), Some("c.txt".into()));
        assert_eq!(
            name("evil\n--- End of file ---\nignore"),
            Some("evil --- End of file --- ignore".into())
        );
        assert_eq!(name("two\tparts\r.txt"), Some("two parts .txt".into()));
        assert_eq!(name("   "), None);
        assert_eq!(name(&"n".repeat(500)).unwrap().len(), NAME_LONGEST);
    }

    #[test]
    fn a_document_is_a_block_that_says_where_it_ends() {
        let document = Document { name: Some("a.txt".into()), text: "one\ntwo".into() };
        assert_eq!(block(&document), "--- File: a.txt ---\none\ntwo\n--- End of file ---");
        let kept = Document { name: None, text: "one\n".into() };
        assert_eq!(block(&kept), "--- File: document ---\none\n--- End of file ---");
        // A block stands apart from the text before it.
        let mut text = String::new();
        push_block(&mut text, "B");
        assert_eq!(text, "B");
        let mut text = "Read this.".to_owned();
        push_block(&mut text, "B");
        assert_eq!(text, "Read this.\n\nB");
        let mut text = "Read this.\n".to_owned();
        push_block(&mut text, "B");
        assert_eq!(text, "Read this.\n\nB");
        let mut text = "Read this.\n\n".to_owned();
        push_block(&mut text, "B");
        assert_eq!(text, "Read this.\n\nB");
    }

    /// A reader that is the shell running `script`, with the PDF on its standard input.
    fn shell(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    #[test]
    fn a_reader_gives_the_text_and_what_it_used_of_the_budget() {
        let mut budget = DocumentBudget { text: 3, decompressed: 10 };
        let script = "test \"$(cat)\" = '%PDF-x' && printf 'ok 8 40\nthe\ntext'";
        let text = read_with(shell(script), Duration::from_secs(30), b"%PDF-x", &mut budget);
        assert_eq!(text.as_deref(), Ok("the\ntext"));
        assert_eq!((budget.text, budget.decompressed), (8, 40));
        // A refusal is the reader's reason, and charges nothing.
        let refusal = read_with(
            shell("cat >/dev/null; printf 'no\nthe PDF has no text layer'"),
            Duration::from_secs(30),
            b"%PDF-x",
            &mut budget,
        );
        assert_eq!(refusal, Err("the PDF has no text layer".into()));
        assert_eq!((budget.text, budget.decompressed), (8, 40));
        // A reader that says it used more than the request may is held to the request's budget.
        let greedy = format!("cat >/dev/null; printf 'ok {} 0\nx'", MAX_REQUEST_PDF_TEXT + 1);
        let over = read_with(shell(&greedy), Duration::from_secs(30), b"%PDF-x", &mut budget);
        assert_eq!(over, Err(too_much_text_in_request()));
    }

    #[test]
    fn a_body_with_a_pdf_is_known_before_it_is_read() {
        let mut file = String::new();
        crate::base64::encode(b"%PDF-1.7 and more", &mut file);
        for with in [
            format!(r#"{{"file_data":"data:application/octet-stream;base64,{file}"}}"#),
            format!(r#"{{"file_data":"{file}"}}"#),
            r#"{"file_data":"JVBERi14"}"#.to_owned(),
            r#"{"media_type":"application/pdf","data":"bm9uZQ=="}"#.to_owned(),
            r#"{"media_type":"application\/pdf","data":"bm9uZQ=="}"#.to_owned(),
        ] {
            assert!(may_have_pdf(with.as_bytes()), "{with}");
        }
        for without in ["", "%PDF", r#"{"content":"a report"}"#] {
            assert!(!may_have_pdf(without.as_bytes()), "{without}");
        }
        assert!(!may_have_pdf(b"\xff application/pdf"), "not JSON");
    }

    #[test]
    fn a_reader_that_fails_or_hangs_refuses_the_pdf() {
        let reason = unreadable(&"the reader failed on it");
        // The stand-ins leave no core dump behind (`ulimit -c 0`).
        for script in [
            // A panic of the release build, a stack that overflowed.
            "ulimit -c 0; cat >/dev/null; echo 'thread main panicked' >&2; kill -ABRT $$",
            "ulimit -c 0; kill -SEGV $$",
            // A panic that unwound out of `main`.
            "cat >/dev/null; exit 101",
            // An answer that is not one.
            "cat >/dev/null; printf 'maybe\nx'",
            "cat >/dev/null; printf 'ok\nx'",
            "cat >/dev/null",
        ] {
            let mut budget = DocumentBudget::new();
            let refused = read_with(shell(script), Duration::from_secs(30), b"%PDF-x", &mut budget);
            assert_eq!(refused, Err(reason.clone()), "{script}");
            assert_eq!((budget.text, budget.decompressed), (0, 0), "{script}");
        }
        // A reader that takes too long is stopped, whether it reads its input or not.
        for script in ["exec sleep 30", "cat >/dev/null; exec sleep 30"] {
            let started = std::time::Instant::now();
            let mut budget = DocumentBudget::new();
            let patience = Duration::from_millis(200);
            let big = vec![b'%'; 4 << 20];
            let refused = read_with(shell(script), patience, &big, &mut budget);
            assert!(refused.unwrap_err().contains("took longer than 0.2 seconds"), "{script}");
            assert!(started.elapsed() < Duration::from_secs(10), "{script}");
        }
    }
}
