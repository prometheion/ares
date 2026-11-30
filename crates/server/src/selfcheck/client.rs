//! The self-check's requests: HTTP/1.1 over a socket to the server it started
//! on this machine, as any client sends them. One connection per request,
//! closed by the server after its answer (`Connection: close`).

use std::net::SocketAddr;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// How long one request may take: a prompt of 32k tokens on a mixture of
/// experts that reads its experts from a slow drive takes minutes.
const PATIENCE: Duration = Duration::from_secs(3600);

/// A client of the server at one address.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Client {
    address: SocketAddr,
}

/// An answer that is no success, or a request that got no answer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Failed(pub String);

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Client {
    pub(crate) fn new(address: SocketAddr) -> Self {
        Self { address }
    }

    /// Posts `body` as JSON to `path` and returns the JSON of a 200 answer.
    pub(crate) async fn post(&self, path: &str, body: &Value) -> Result<Value, Failed> {
        let body = body.to_string();
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.address,
            body.len()
        );
        let exchange = async {
            let mut stream = TcpStream::connect(self.address).await?;
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(body.as_bytes()).await?;
            let mut answer = Vec::new();
            stream.read_to_end(&mut answer).await?;
            Ok::<_, std::io::Error>(answer)
        };
        let answer = tokio::time::timeout(PATIENCE, exchange)
            .await
            .map_err(|_| Failed(format!("{path}: no answer within {} s", PATIENCE.as_secs())))?
            .map_err(|e| Failed(format!("{path}: {e}")))?;
        let (status, body) = parse(&answer).map_err(|why| Failed(format!("{path}: {why}")))?;
        let json: Value = serde_json::from_slice(&body)
            .map_err(|e| Failed(format!("{path}: the answer ({status}) is no JSON: {e}")))?;
        if status != 200 {
            let message = json
                .pointer("/error/message")
                .and_then(Value::as_str)
                .map_or_else(|| json.to_string(), str::to_owned);
            return Err(Failed(format!("{path}: {status}: {message}")));
        }
        Ok(json)
    }
}

/// The status and the body of an HTTP/1.1 answer, its body whole or in chunks.
fn parse(answer: &[u8]) -> Result<(u16, Vec<u8>), String> {
    let end = answer
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "the answer has no end of its head".to_owned())?;
    let head = std::str::from_utf8(&answer[..end]).map_err(|_| "the head is no text")?;
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("no status in '{head}'"))?;
    let chunked = lines.any(|line| {
        let line = line.to_ascii_lowercase();
        line.starts_with("transfer-encoding:") && line.contains("chunked")
    });
    let body = &answer[end + 4..];
    if !chunked {
        return Ok((status, body.to_vec()));
    }
    let mut whole = Vec::new();
    let mut rest = body;
    loop {
        let line_end =
            rest.windows(2).position(|w| w == b"\r\n").ok_or("a chunk without its size")?;
        let size = std::str::from_utf8(&rest[..line_end])
            .ok()
            .and_then(|size| usize::from_str_radix(size.split(';').next()?.trim(), 16).ok())
            .ok_or("a chunk size that is no number")?;
        rest = &rest[line_end + 2..];
        if size == 0 {
            return Ok((status, whole));
        }
        if rest.len() < size + 2 {
            return Err("a chunk cut short".to_owned());
        }
        whole.extend_from_slice(&rest[..size]);
        rest = &rest[size + 2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_is_read_whole_and_in_chunks() {
        let plain = b"HTTP/1.1 200 OK\r\ncontent-length: 7\r\n\r\n{\"a\":1}";
        assert_eq!(parse(plain).unwrap(), (200, b"{\"a\":1}".to_vec()));
        let chunked =
            b"HTTP/1.1 400 Bad Request\r\nTransfer-Encoding: chunked\r\n\r\n3\r\n{\"a\r\n4\r\n\":1}\r\n0\r\n\r\n";
        assert_eq!(parse(chunked).unwrap(), (400, b"{\"a\":1}".to_vec()));
        assert!(parse(b"HTTP/1.1 200 OK\r\n").is_err());
    }
}
