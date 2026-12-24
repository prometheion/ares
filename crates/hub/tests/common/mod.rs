//! An HTTP/1.1 server of the tests: it serves bytes it was given with ranges and redirects, can be
//! told to fail in each way a download meets, and keeps every request it was sent.

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ares_hub::client::Pace;
use ares_hub::{Dir, File, Source};
use sha2::{Digest, Sha256};

/// What becomes of one request.
#[derive(Debug, Clone)]
pub enum Act {
    /// It is answered as it should be.
    Serve,
    /// The body ends after this many bytes, and the connection with it.
    Cut(usize),
    /// The byte at this offset of the file is another one.
    Flip(usize),
    /// A status without a body, with these headers.
    Status(u16, Vec<(String, String)>),
    /// A redirect with these headers.
    Redirect(String, Vec<(String, String)>),
    /// The whole file, as a server without ranges sends it.
    Whole,
    /// The same, which ends after this many bytes.
    WholeCut(usize),
    /// Nothing for this long, then the end of the connection.
    Hang(Duration),
    /// The file's bytes, this many at a time with a pause.
    Slow(usize, Duration),
}

#[derive(Default)]
struct Inner {
    files: HashMap<String, Vec<u8>>,
    acts: VecDeque<Act>,
    always: Option<Act>,
    requests: Vec<String>,
}

#[derive(Clone)]
pub struct Server {
    pub origin: String,
    inner: Arc<Mutex<Inner>>,
    /// Nobody listens on the port when it is set.
    gone: Arc<AtomicBool>,
}

impl Server {
    pub fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let inner = Arc::new(Mutex::new(Inner::default()));
        let server = Self { origin, inner, gone: Arc::default() };
        server.listen(listener);
        server
    }

    fn listen(&self, listener: TcpListener) {
        let (shared, gone) = (self.inner.clone(), self.gone.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if gone.load(Ordering::Acquire) {
                    drop(listener);
                    gone.store(false, Ordering::Release);
                    return;
                }
                let shared = shared.clone();
                std::thread::spawn(move || while serve(&stream, &shared) {});
            }
        });
    }

    /// Nobody listens on the port any more.
    pub fn leave(&self) {
        self.gone.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.origin.trim_start_matches("http://"));
        while self.gone.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The server listens again, on the same port.
    pub fn back(&self) {
        let address = self.origin.trim_start_matches("http://");
        self.listen(TcpListener::bind(address).unwrap());
    }

    /// Gives the server the bytes of a file of a repository.
    pub fn add(&self, source: &Source, file: &File, bytes: &[u8]) {
        self.put(&path_of(source, file), bytes);
    }

    pub fn put(&self, path: &str, bytes: &[u8]) {
        self.inner.lock().unwrap().files.insert(path.to_owned(), bytes.to_vec());
    }

    /// What becomes of the next requests, one each; after them everything is served.
    pub fn then(&self, acts: impl IntoIterator<Item = Act>) {
        self.inner.lock().unwrap().acts.extend(acts);
    }

    /// What becomes of every request without one of its own.
    pub fn always(&self, act: Act) {
        self.inner.lock().unwrap().always = Some(act);
    }

    /// The heads of the requests so far, taken away.
    pub fn requests(&self) -> Vec<String> {
        std::mem::take(&mut self.inner.lock().unwrap().requests)
    }

    /// The ranges the requests so far asked for, taken away.
    pub fn ranges(&self) -> Vec<String> {
        let range = |head: &String| {
            let line = head.lines().find(|line| line.to_ascii_lowercase().starts_with("range:"));
            line.map(|line| line[6..].trim().to_owned()).unwrap_or_default()
        };
        self.requests().iter().map(range).collect()
    }
}

pub fn path_of(source: &Source, file: &File) -> String {
    format!("/{}/resolve/{}/{}", source.repository, source.revision, file.path)
}

fn serve(stream: &TcpStream, shared: &Mutex<Inner>) -> bool {
    let mut head = String::new();
    let mut reader = BufReader::new(stream);
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return false;
        }
        if line.trim().is_empty() {
            break;
        }
        head.push_str(&line);
    }
    let path = head.split_whitespace().nth(1).unwrap_or("").to_owned();
    let (act, bytes) = {
        let mut inner = shared.lock().unwrap();
        inner.requests.push(head.clone());
        let always = inner.always.clone();
        let act = inner.acts.pop_front().or(always).unwrap_or(Act::Serve);
        (act, inner.files.get(path.split('?').next().unwrap()).cloned())
    };
    let mut out = stream;
    let mut plain = |status: u16, headers: &[(String, String)]| {
        let lines: String = headers.iter().map(|(n, v)| format!("{n}: {v}\r\n")).collect();
        let head = format!("HTTP/1.1 {status} X\r\ncontent-length: 0\r\n{lines}\r\n");
        out.write_all(head.as_bytes()).is_ok()
    };
    match &act {
        Act::Status(status, headers) => return plain(*status, headers),
        Act::Redirect(to, headers) => {
            let mut headers = headers.clone();
            headers.push(("location".into(), to.clone()));
            return plain(302, &headers);
        }
        Act::Hang(time) => {
            std::thread::sleep(*time);
            let _ = stream.shutdown(std::net::Shutdown::Both);
            return false;
        }
        _ => {}
    }
    let Some(mut bytes) = bytes else { return plain(404, &[]) };
    if let Act::Flip(at) = act {
        bytes[at] ^= 1;
    }
    let whole = matches!(act, Act::Whole | Act::WholeCut(_));
    let range = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        let range = name.eq_ignore_ascii_case("range").then(|| value.trim())?;
        let (from, to) = range.strip_prefix("bytes=")?.split_once('-')?;
        Some((from.parse::<usize>().ok()?, to.parse::<usize>().ok()?))
    });
    let (head, body) = match range {
        Some((from, _)) if !whole && from >= bytes.len() => {
            return plain(416, &[]);
        }
        Some((from, to)) if !whole => {
            let to = to.min(bytes.len() - 1);
            let head = format!(
                "HTTP/1.1 206 X\r\ncontent-range: bytes {from}-{to}/{}\r\ncontent-length: \
                 {}\r\n\r\n",
                bytes.len(),
                to + 1 - from
            );
            (head, &bytes[from..=to])
        }
        _ => {
            let head = format!("HTTP/1.1 200 X\r\ncontent-length: {}\r\n\r\n", bytes.len());
            (head, &bytes[..])
        }
    };
    if out.write_all(head.as_bytes()).is_err() {
        return false;
    }
    match act {
        Act::Cut(n) | Act::WholeCut(n) => {
            let _ = out.write_all(&body[..n.min(body.len())]);
            let _ = stream.shutdown(std::net::Shutdown::Both);
            false
        }
        Act::Slow(n, pause) => {
            for piece in body.chunks(n) {
                if out.write_all(piece).and_then(|()| out.flush()).is_err() {
                    return false;
                }
                std::thread::sleep(pause);
            }
            true
        }
        _ => out.write_all(body).is_ok(),
    }
}

/// A pace for tests: short waits, and ranges of 1000 bytes.
pub fn pace() -> Pace {
    Pace {
        connect: Duration::from_secs(5),
        answer: Duration::from_millis(500),
        body: Duration::from_secs(10),
        wait: Duration::from_millis(2),
        longest_wait: Duration::from_millis(20),
        tries: 5,
        patience: Duration::from_millis(400),
        patient_with_a_part: true,
        limit: None,
        sync_bytes: 1 << 20,
        sync_time: Duration::from_secs(60),
        first: 1000,
        least: 1000,
        most: 1000,
        range_time: Duration::from_secs(60),
    }
}

pub const SOURCE: Source = Source { repository: "someone/Model-GGUF", revision: "0123abcd" };

/// A file of `bytes` made-up bytes, as a table would name it.
pub fn file(path: &str, bytes: usize, seed: u8) -> (File, Vec<u8>) {
    let data: Vec<u8> = (0..bytes).map(|i| ((i * 31 + i / 251) as u8).wrapping_add(seed)).collect();
    (file_of(path, &data), data)
}

/// A file of these bytes, as a table would name it.
pub fn file_of(path: &str, data: &[u8]) -> File {
    let sha256: String = Sha256::digest(data).iter().map(|byte| format!("{byte:02x}")).collect();
    File {
        path: path.to_owned().leak(),
        bytes: data.len() as u64,
        sha256: sha256.leak(),
        older: &[],
    }
}

/// Leaves `bytes` as the part of a file in `dir`, of which `synced` are known to be on the drive.
pub fn leave_part(dir: &Dir, file: &File, bytes: &[u8], synced: usize) -> std::path::PathBuf {
    let part = dir.part(&SOURCE, file);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, bytes).unwrap();
    let mut side = part.clone().into_os_string();
    side.push(".synced");
    std::fs::write(side, format!("{synced}\n")).unwrap();
    part
}

/// A directory of the test, empty.
pub fn scratch(name: &str) -> std::path::PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR").map(std::path::PathBuf::from);
    let path = base
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("ares-hub-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    path
}
