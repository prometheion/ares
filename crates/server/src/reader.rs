//! Files of requests that are read in a process of their own: PDFs
//! (`documents`) and images (`images`).
//!
//! Their parsers meet untrusted bytes, and the release build ends the process
//! on a panic (`panic = "abort"`), as it does on a stack that overflows. The
//! server starts its own image again as the reader, gives it the bytes and
//! takes back the answer, so a file that makes the parser fail is refused with
//! the request's 400 while the server and its models stay up.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

/// How long a reader may take for one file before it is stopped and the file
/// refused: a parser that loops on a file is a refusal too.
pub(crate) const PATIENCE: Duration = Duration::from_secs(60);

/// The most address space a reader may take (`RLIMIT_AS`): what the parsers
/// build of a file they are given stays far below it (each bounds what it
/// decodes), and a file that would take more ends the reader, not the
/// machine's memory that the server's models hold.
const ADDRESS_SPACE: u64 = 8 << 30;

/// The program that reads the files: the server's own image
/// (`/proc/self/exe`), set at its start ([`read_files_with`]).
static PROGRAM: OnceLock<PathBuf> = OnceLock::new();

/// Names the program that reads the PDFs and images of requests: an image of
/// this server, which reads one file when a variable of the environment says
/// so. The server sets it to itself at its start; a test that serves the
/// routes in its own process names the `ares` binary. Without it such a file
/// is refused (outside the unit tests of this crate, which read it here).
pub fn read_files_with(program: PathBuf) {
    let _ = PROGRAM.set(program);
}

pub(crate) fn program() -> Option<&'static Path> {
    PROGRAM.get().map(PathBuf::as_path)
}

/// Bounds the reader's own process before it meets the file: at most
/// [`ADDRESS_SPACE`] of address space, and no core dump when the parser
/// fails. The release build aborts on a panic, so every file that breaks the
/// parser ends the reader with a signal that dumps core; a client that sends
/// such files again and again would have the machine's core handler
/// (systemd-coredump) store a core of a process named `ares` each time, and
/// list it beside real crashes of the server. A core size of 0 keeps the core
/// from being written; a process that may not be dumped is not handed to the
/// core handler at all (with the size alone, systemd-coredump still logs
/// every crash).
pub(crate) fn bound() -> std::io::Result<()> {
    let check = |done: libc::c_int| {
        if done == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    };
    let memory = libc::rlimit { rlim_cur: ADDRESS_SPACE, rlim_max: ADDRESS_SPACE };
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

/// Runs `command` as the reader of the file `bytes`, `what` it is ("a PDF"),
/// stopped after `patience`: its answer, or why there is none, for the client.
pub(crate) fn run(
    mut command: Command,
    patience: Duration,
    what: &str,
    bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let failed = |why: &dyn std::fmt::Display| failed(what, why);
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
        tracing::warn!("the reader of {what} took longer than {patience:?} and was stopped");
        return Err(format!("reading it took longer than {} seconds", patience.as_secs_f64()));
    };
    let words = String::from_utf8_lossy(&error);
    let words = words.lines().find(|line| !line.trim().is_empty()).unwrap_or("").trim();
    let answer = answer.map_err(|error| failed(&error))?;
    if !status.success() {
        return Err(failed(&format!("{status}: {words}")));
    }
    Ok(answer)
}

/// Logs why the reader of `what` failed, and says so for the client.
pub(crate) fn failed(what: &str, why: &dyn std::fmt::Display) -> String {
    tracing::warn!("the reader of {what} failed: {why}");
    "the reader failed on it".into()
}
