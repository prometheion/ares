//! The HTTP client: plain GET requests of byte ranges of one file, to Hugging Face and the hosts it
//! redirects to, and to nothing else.
//!
//! A request carries a generic user agent, the range and nothing about the machine or who runs it:
//! no token, no cookie, no query, no version. The certificate is verified against Mozilla's roots,
//! which are compiled in; no option and no variable of the environment changes that, names another
//! host or puts a proxy between. Redirects are followed by hand, at most five, each only to
//! a host the rule allows.

use std::io::{self, Read};
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Duration;

use ureq::http::{HeaderMap, Uri};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::table::{File, Source};

/// The most redirects one request follows.
const REDIRECTS: usize = 5;

/// How long the client waits, and how much it asks for at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pace {
    /// To connect, with the certificate's check.
    pub connect: Duration,
    /// For the head of the answer, and for any one read of its body.
    pub answer: Duration,
    /// For the body of one range.
    pub body: Duration,
    /// Before the second try after a failure; it doubles from try to try.
    pub wait: Duration,
    /// The longest wait between two tries, also one a server asks for (`retry-after`).
    pub longest_wait: Duration,
    /// How many tries in a row a download may fail of which nothing is there yet: the network or
    /// the host may not be there at all, and whoever waits should know soon.
    pub tries: u32,
    /// How long a download of which something is there goes on trying without a single new byte.
    pub patience: Duration,
    /// Whether a part an earlier fetch left counts as something there, so that an outage from the
    /// first request on is waited out for `patience` too. A model the user asked for waits so; an
    /// optional file ([`Hub::optional`]) waits so only once a byte of it came in this fetch.
    pub patient_with_a_part: bool,
    /// The most a download may take, for a file nobody waits for ([`Hub::unasked`]). It ends as soon
    /// as the rate says that it would take longer, and keeps what came.
    pub limit: Option<Duration>,
    /// The part is synced when so much came since it was synced last, or so much time went by.
    pub sync_bytes: u64,
    pub sync_time: Duration,
    /// The first range of a download. The ranges after it are what the rate so far fills in
    /// `range_time`, between `least` and `most`.
    pub first: u64,
    pub least: u64,
    pub most: u64,
    pub range_time: Duration,
}

impl Default for Pace {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(15),
            answer: Duration::from_secs(30),
            body: Duration::from_secs(300),
            wait: Duration::from_secs(1),
            longest_wait: Duration::from_secs(60),
            tries: 5,
            patience: Duration::from_secs(30 * 60),
            patient_with_a_part: true,
            limit: None,
            sync_bytes: 256 << 20,
            sync_time: Duration::from_secs(30),
            first: 64 << 20,
            least: 16 << 20,
            most: 4 << 30,
            range_time: Duration::from_secs(60),
        }
    }
}

/// The hosts a request may go to.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Hosts {
    /// `huggingface.co` and the hosts under it and under `hf.co`, over TLS.
    HuggingFace,
    /// One origin of plain HTTP (`http://127.0.0.1:1234`): a server of a test.
    Origin(String),
}

/// Whether a redirect may go to `uri`.
fn allowed(hosts: &Hosts, uri: &Uri) -> bool {
    let (Some(scheme), Some(authority)) = (uri.scheme_str(), uri.authority()) else {
        return false;
    };
    // A name before the host (user@host) is never part of these addresses.
    if authority.as_str().contains('@') {
        return false;
    }
    match hosts {
        Hosts::HuggingFace => {
            let host = authority.host().to_ascii_lowercase();
            scheme == "https"
                && matches!(authority.port_u16(), None | Some(443))
                && (host == "huggingface.co"
                    || host.ends_with(".huggingface.co")
                    || host.ends_with(".hf.co"))
        }
        Hosts::Origin(origin) => format!("{scheme}://{authority}") == *origin,
    }
}

/// Where Ares fetches from.
#[derive(Debug, Clone)]
pub struct Hub {
    agent: ureq::Agent,
    base: String,
    hosts: Hosts,
    pace: Pace,
}

/// Why a request did not bring the bytes.
#[derive(Debug)]
pub(crate) enum Refused {
    /// The network, or the server for the moment: another try may go well.
    Passing { why: String, after: Option<Duration> },
    /// The network, in a way another try does not change (a certificate).
    Network(String),
    /// The server's answer, in a way another try does not change.
    Status(u16),
    /// The range begins behind the end of what the server has.
    Range,
    /// A redirect to a host Ares does not fetch from, or one redirect too many.
    Redirect(String),
    /// The server has another file under the name.
    AnotherFile(String),
}

/// What happens to a request, in this order: the answer begins, its bytes come, it ends. Or it is
/// refused. The channel closes behind the last one.
pub(crate) enum Event {
    /// The offsets of the first byte that comes and behind the last one.
    Begins {
        from: u64,
        end: u64,
    },
    Bytes(Vec<u8>),
    /// The body ended, whole or early.
    Ends,
    /// The connection broke while the body came.
    Breaks(String),
    Refused(Refused),
}

/// The body of an answer.
pub(crate) struct Answer {
    pub body: Box<dyn Read + Send>,
    /// The offset of its first byte in the file: the one asked for, or 0 from a server that knows
    /// no ranges.
    pub from: u64,
    /// The offset behind its last byte: the body never gives more.
    pub end: u64,
}

impl Hub {
    /// Hugging Face, over TLS alone.
    pub fn hugging_face() -> Self {
        Self::build("https://huggingface.co".to_owned(), Hosts::HuggingFace, Pace::default())
    }

    /// A server of plain HTTP at `origin` (`http://127.0.0.1:1234`), for tests: the same client
    /// with that one host in place of Hugging Face's.
    pub fn at(origin: &str, pace: Pace) -> Self {
        Self::build(origin.to_owned(), Hosts::Origin(origin.to_owned()), pace)
    }

    /// Hugging Face's client with the base address of a test: the rule for hosts, TLS and its roots
    /// are the real ones.
    #[cfg(test)]
    pub(crate) fn strict_at(base: &str, pace: Pace) -> Self {
        Self::build(base.to_owned(), Hosts::HuggingFace, pace)
    }

    fn build(base: String, hosts: Hosts, pace: Pace) -> Self {
        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::WebPki)
            .build();
        let agent = ureq::Agent::config_builder()
            .https_only(hosts == Hosts::HuggingFace)
            .tls_config(tls)
            .proxy(None)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .user_agent("ares")
            .accept_encoding("identity")
            .timeout_connect(Some(pace.connect))
            .timeout_resolve(Some(pace.connect))
            .timeout_recv_response(Some(pace.answer))
            .timeout_per_read(Some(pace.answer))
            .timeout_recv_body(Some(pace.body))
            .build()
            .into();
        Self { agent, base, hosts, pace }
    }

    /// The same client for a file that is optional (a drafter): a part an earlier fetch left is
    /// no reason to wait out an outage, so that without the network it gives up after `tries`,
    /// as a download that never began, and whoever waits goes on without it.
    pub fn optional(&self) -> Self {
        Self { pace: Pace { patient_with_a_part: false, ..self.pace }, ..self.clone() }
    }

    /// The same client for a file nobody asked for (a drafter by default), which must not hold up
    /// what waits behind it: one try to reach the host, some seconds for an answer or for a
    /// connection that broke, and a download that would take longer than `limit` ends early.
    pub fn unasked(&self, limit: Duration) -> Self {
        let pace = Pace {
            connect: self.pace.connect.min(Duration::from_secs(5)),
            answer: self.pace.answer.min(Duration::from_secs(10)),
            tries: 1,
            patience: self.pace.patience.min(Duration::from_secs(15)),
            patient_with_a_part: false,
            limit: Some(limit),
            ..self.pace
        };
        // The agent has the waits of its requests from when it is built.
        Self::build(self.base.clone(), self.hosts.clone(), pace)
    }

    pub(crate) fn pace(&self) -> &Pace {
        &self.pace
    }

    /// The address of a file: the one place every request begins at.
    pub fn url(&self, source: &Source, file: &File) -> String {
        format!("{}/{}/resolve/{}/{}", self.base, source.repository, source.revision, file.path)
    }

    /// Asks for the bytes `from..to` of a file, on a thread of its own: whoever waits for what comes
    /// can stop waiting at once, however long the network hangs. Nobody listening ends the thread
    /// with its next event.
    pub(crate) fn ask(&self, source: &Source, file: &File, from: u64, to: u64) -> Receiver<Event> {
        let (say, events) = sync_channel(4);
        let (hub, source) = (self.clone(), *source);
        let file =
            File { path: file.path, bytes: file.bytes, sha256: file.sha256, older: file.older };
        let failed = say.clone();
        let work = move || {
            let mut answer = match hub.range(&source, &file, from, to) {
                Ok(answer) => answer,
                Err(refused) => {
                    let _ = say.send(Event::Refused(refused));
                    return;
                }
            };
            if say.send(Event::Begins { from: answer.from, end: answer.end }).is_err() {
                return;
            }
            let mut block = vec![0u8; 256 << 10];
            loop {
                let event = match answer.body.read(&mut block) {
                    Ok(0) => Event::Ends,
                    Ok(n) => Event::Bytes(block[..n].to_vec()),
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => Event::Breaks(error.to_string()),
                };
                let last = !matches!(event, Event::Bytes(_));
                if say.send(event).is_err() || last {
                    return;
                }
            }
        };
        if let Err(error) = std::thread::Builder::new().name("ares-fetch".into()).spawn(work) {
            let why = format!("no thread for the request: {error}");
            let _ = failed.send(Event::Refused(Refused::Passing { why, after: None }));
        }
        events
    }

    /// Asks for the bytes `from..to` of a file.
    pub(crate) fn range(
        &self,
        source: &Source,
        file: &File,
        from: u64,
        to: u64,
    ) -> Result<Answer, Refused> {
        let mut url = self.url(source, file);
        for hop in 0..=REDIRECTS {
            let request =
                self.agent.get(&url).header("range", format!("bytes={from}-{}", to - 1)).call();
            let response = request.map_err(failure)?;
            let status = response.status().as_u16();
            if matches!(status, 200 | 206 | 301 | 302 | 303 | 307 | 308) {
                same_file(response.headers(), source, file)?;
            }
            match status {
                301 | 302 | 303 | 307 | 308 => {
                    if hop == REDIRECTS {
                        return Err(Refused::Redirect(format!("more than {REDIRECTS} redirects")));
                    }
                    let location = text(response.headers(), "location").unwrap_or_default();
                    // A path is one of the same host.
                    let next = if location.starts_with('/') && !location.starts_with("//") {
                        let end = url.find("://").map_or(0, |at| at + 3);
                        let origin = url[end..].find('/').map_or(url.len(), |at| end + at);
                        format!("{}{location}", &url[..origin])
                    } else {
                        location
                    };
                    match next.parse::<Uri>() {
                        Ok(uri) if allowed(&self.hosts, &uri) => url = next,
                        Ok(uri) => {
                            return Err(Refused::Redirect(format!(
                                "a redirect to {}://{}",
                                uri.scheme_str().unwrap_or("?"),
                                uri.authority().map_or("?", |authority| authority.host()),
                            )));
                        }
                        Err(_) => {
                            return Err(Refused::Redirect("a redirect to no address".to_owned()));
                        }
                    }
                }
                206 => {
                    let range = text(response.headers(), "content-range").unwrap_or_default();
                    return match content_range(&range) {
                        Some((_, _, total)) if total != file.bytes => {
                            Err(Refused::AnotherFile(format!("{total} bytes, not {}", file.bytes)))
                        }
                        Some((first, last, _)) if first == from && last < to => {
                            let body = response.into_body().into_reader();
                            let body = Box::new(body.take(last + 1 - first));
                            Ok(Answer { body, from, end: last + 1 })
                        }
                        _ => Err(Refused::Passing {
                            why: format!("the answer is the range '{range}', not the one asked"),
                            after: None,
                        }),
                    };
                }
                // A server without ranges sends the whole file.
                200 => {
                    let length = text(response.headers(), "content-length");
                    let length = length.and_then(|length| length.parse::<u64>().ok());
                    if let Some(other) = length.filter(|length| *length != file.bytes) {
                        return Err(Refused::AnotherFile(format!(
                            "{other} bytes, not {}",
                            file.bytes
                        )));
                    }
                    let body = response.into_body().into_reader();
                    let body = Box::new(body.take(file.bytes));
                    return Ok(Answer { body, from: 0, end: file.bytes });
                }
                416 => return Err(Refused::Range),
                408 | 429 | 500..=599 => {
                    let after = text(response.headers(), "retry-after");
                    let after = after.and_then(|s| s.trim().parse().ok()).map(Duration::from_secs);
                    return Err(Refused::Passing {
                        why: format!("the server answered {status}"),
                        after: after.map(|after| after.min(self.pace.longest_wait)),
                    });
                }
                other => return Err(Refused::Status(other)),
            }
        }
        unreachable!("the last redirect returns")
    }
}

fn text(headers: &HeaderMap, name: &str) -> Option<String> {
    headers.get(name).and_then(|value| value.to_str().ok()).map(str::to_owned)
}

/// What Hugging Face says of the file a name leads to, where it says it: the size, the sha256 and the
/// revision must be the table's, or nothing of it is read.
fn same_file(headers: &HeaderMap, source: &Source, file: &File) -> Result<(), Refused> {
    let differs = |what: &str, found: String, wanted: &str| {
        if found == wanted {
            return Ok(());
        }
        Err(Refused::AnotherFile(format!("{what} {found}, not {wanted}")))
    };
    if let Some(size) = text(headers, "x-linked-size") {
        differs("the size", size, &file.bytes.to_string())?;
    }
    if let Some(etag) = text(headers, "x-linked-etag") {
        differs("the sha256", etag.trim_matches('"').to_owned(), file.sha256)?;
    }
    if let Some(commit) = text(headers, "x-repo-commit") {
        differs("the revision", commit, source.revision)?;
    }
    Ok(())
}

/// `bytes 0-99/1000`: the first byte, the last one and the size of the whole.
fn content_range(value: &str) -> Option<(u64, u64, u64)> {
    let (range, total) = value.trim().strip_prefix("bytes ")?.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    let (first, last) = (first.parse().ok()?, last.parse().ok()?);
    (first <= last).then_some((first, last, total.parse().ok()?))
}

/// What a request that brought no answer failed of.
fn failure(error: ureq::Error) -> Refused {
    match error {
        ureq::Error::RequireHttpsOnly(_) => Refused::Redirect("an address without TLS".to_owned()),
        ureq::Error::BadUri(uri) => Refused::Redirect(format!("no address: '{uri}'")),
        ureq::Error::Rustls(error) => Refused::Network(format!("TLS: {error}")),
        ureq::Error::Tls(why) => Refused::Network(format!("TLS: {why}")),
        ureq::Error::Io(error) if bad_certificate(&error) => {
            Refused::Network(format!("TLS: {error}"))
        }
        ureq::Error::HostNotFound => Refused::Passing {
            why: "the name of the host was not resolved".to_owned(),
            after: None,
        },
        other => Refused::Passing { why: other.to_string(), after: None },
    }
}

/// Whether the connection ended over the server's certificate, which rustls reports through the
/// connection's errors.
fn bad_certificate(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::InvalidData
        && error.get_ref().is_some_and(|inner| inner.to_string().contains("certificate"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_hugging_face_and_its_own_hosts_are_redirected_to() {
        let goes = |to: &str| allowed(&Hosts::HuggingFace, &to.parse().unwrap());
        for to in [
            "https://huggingface.co/a/b",
            "https://HuggingFace.co/a",
            "https://cdn-lfs.huggingface.co/a?X=1",
            "https://us.aws.cdn.hf.co/a",
            "https://cas-bridge.xethub.hf.co:443/a",
        ] {
            assert!(goes(to), "{to}");
        }
        for to in [
            "http://huggingface.co/a",
            "https://huggingface.co:8443/a",
            "https://huggingface.co.example.org/a",
            "https://nothuggingface.co/a",
            "https://nothf.co/a",
            "https://hf.co.example.org/a",
            "https://huggingface.co@example.org/a",
            "https://user@huggingface.co/a",
            "https://example.org/huggingface.co",
            "/relative",
        ] {
            assert!(!goes(to), "{to}");
        }
        let origin = Hosts::Origin("http://127.0.0.1:80".to_owned());
        assert!(allowed(&origin, &"http://127.0.0.1:80/a".parse().unwrap()));
        assert!(!allowed(&origin, &"http://127.0.0.1:81/a".parse().unwrap()));
        assert!(!allowed(&origin, &"https://huggingface.co/a".parse().unwrap()));
    }

    #[test]
    fn an_optional_file_is_not_waited_for_on_an_earlier_part_alone() {
        let hub = Hub::hugging_face();
        assert!(hub.pace().patient_with_a_part);
        let optional = hub.optional();
        assert!(!optional.pace().patient_with_a_part);
        assert_eq!(optional.pace().patience, hub.pace().patience);
        assert_eq!((optional.base.as_str(), &optional.hosts), (hub.base.as_str(), &hub.hosts));
    }

    #[test]
    fn a_file_nobody_asked_for_is_tried_once_and_for_seconds() {
        let hub = Hub::hugging_face();
        let unasked = hub.unasked(Duration::from_secs(60));
        let pace = unasked.pace();
        assert_eq!((pace.tries, pace.patient_with_a_part), (1, false));
        assert_eq!(pace.limit, Some(Duration::from_secs(60)));
        assert!(pace.connect + pace.answer + pace.patience <= Duration::from_secs(30));
        assert_eq!((unasked.base.as_str(), &unasked.hosts), (hub.base.as_str(), &hub.hosts));
        assert!(unasked.agent.config().https_only(), "the same rules");
        assert_eq!(hub.pace().limit, None);
    }

    #[test]
    fn a_content_range_is_read_or_refused() {
        assert_eq!(content_range("bytes 0-99/1000"), Some((0, 99, 1000)));
        for bad in ["", "bytes */1000", "bytes 9-1/1000", "bytes 0-99/*", "0-99/1000"] {
            assert_eq!(content_range(bad), None, "{bad}");
        }
    }

    const SOURCE: Source = Source { repository: "someone/Model-GGUF", revision: "0123abcd" };
    const FILE: File = File { path: "model.gguf", bytes: 100, sha256: "00", older: &[] };

    fn pace() -> Pace {
        let short = Duration::from_secs(5);
        Pace { connect: short, answer: short, body: short, ..Pace::default() }
    }

    /// A TLS server with a certificate of its own making, a key and a certificate of the tests for
    /// `localhost` alone; answers whether a handshake ever went through.
    fn self_signed() -> (u16, std::sync::Arc<std::sync::atomic::AtomicBool>) {
        use std::sync::atomic::{AtomicBool, Ordering};
        let chain = vec![include_bytes!("../tests/data/self-signed.der").to_vec().into()];
        let key = include_bytes!("../tests/data/self-signed-key.der").to_vec();
        let key = rustls::pki_types::PrivatePkcs8KeyDer::from(key).into();
        let provider = std::sync::Arc::new(rustls::crypto::ring::default_provider());
        let config = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(chain, key)
            .unwrap();
        let config = std::sync::Arc::new(config);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let through = std::sync::Arc::new(AtomicBool::new(false));
        let seen = through.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut session = rustls::ServerConnection::new(config.clone()).unwrap();
                while session.is_handshaking() && session.complete_io(&mut stream).is_ok() {}
                // A byte of a request, and not the client's alert about the certificate.
                let mut byte = [0];
                if rustls::Stream::new(&mut session, &mut stream).read(&mut byte).unwrap_or(0) > 0 {
                    seen.store(true, Ordering::Release);
                }
            }
        });
        (port, through)
    }

    #[test]
    fn a_certificate_nobody_signed_is_refused() {
        let (port, through) = self_signed();
        let hub = Hub::strict_at(&format!("https://localhost:{port}"), pace());
        match hub.range(&SOURCE, &FILE, 0, 100) {
            Err(Refused::Network(why)) => assert!(why.contains("certificate"), "{why}"),
            other => panic!("{:?}", other.map(|_| ())),
        }
        assert!(!through.load(std::sync::atomic::Ordering::Acquire), "no request was sent");
    }

    #[test]
    fn an_address_without_tls_is_refused() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let hub = Hub::strict_at(&format!("http://localhost:{port}"), pace());
        let answer = hub.range(&SOURCE, &FILE, 0, 100);
        assert!(matches!(answer, Err(Refused::Redirect(_))), "{:?}", answer.map(|_| ()));
        assert!(listener.accept().is_err(), "nobody connected");
    }

    #[test]
    fn hugging_face_is_the_one_address() {
        let hub = Hub::hugging_face();
        let url = hub.url(&SOURCE, &FILE);
        assert_eq!(url, "https://huggingface.co/someone/Model-GGUF/resolve/0123abcd/model.gguf");
        assert_eq!(hub.hosts, Hosts::HuggingFace);
        let config = hub.agent.config();
        assert!(config.https_only() && config.proxy().is_none());
        assert!(!config.tls_config().disable_verification());
    }
}
