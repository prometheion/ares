//! The log's way to its file or pipe: a queue and a thread of its own.
//!
//! Lines of the log are written by the engine's threads, the step loop among
//! them, and by those that serve requests. A write to a file waits while the
//! drive is busy: with a prompt cache on the same drive, one line took 44 s,
//! and every request stood still meanwhile (#482). So a line is only queued
//! where it is made, and one thread takes the queue to where the log goes.
//!
//! The queue holds a few megabytes. When its destination takes nothing for so
//! long that it is full, lines are lost, and the log says how many as soon as it
//! goes on. A line that a write fails for is lost and counted the same way. The
//! process waits for the queue as it ends ([`flush`], [`flush_after_a_stop`]);
//! what is still queued when it is killed or aborts is lost.

use std::io::{self, Write};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tracing_subscriber::fmt::MakeWriter;

/// The most bytes of lines that wait.
const MOST: usize = 4 << 20;

/// How long the end of the process waits for a destination that takes nothing,
/// when it ends at once: after a signal that asks for that, or a panic.
const AT_THE_END: Duration = Duration::from_secs(5);

/// The same after an orderly stop. The prompt cache has just written all it held,
/// and with the log on the same drive one line took 40 to 48 s then (#482).
const AFTER_A_STOP: Duration = Duration::from_secs(60);

#[derive(Default)]
struct Waiting {
    bytes: Vec<u8>,
    /// The thread is writing what it took.
    writing: bool,
    /// Lines that found no room since the thread last said so.
    lost: u64,
}

#[derive(Default)]
struct Shared {
    waiting: Mutex<Waiting>,
    changed: Condvar,
}

impl Shared {
    fn waiting(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The thread: takes all that waits and writes it, for ever.
    fn write_to(&self, mut to: impl Write) {
        let mut taken = Vec::new();
        // Lines that are lost and not yet told: they are once a write succeeds, since the line
        // that tells of them would be lost as well before that.
        let mut untold = 0;
        loop {
            let mut waiting = self.waiting();
            waiting.writing = false;
            self.changed.notify_all();
            while waiting.bytes.is_empty() && waiting.lost == 0 {
                waiting = self.changed.wait(waiting).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::swap(&mut waiting.bytes, &mut taken);
            waiting.writing = true;
            untold += std::mem::take(&mut waiting.lost);
            drop(waiting);
            let (failed, works) = write_lines(&mut to, &taken);
            untold += failed;
            taken.clear();
            if works && untold > 0 {
                tracing::warn!("{untold} lines of the log were lost: its destination took none");
                untold = 0;
            }
        }
    }

    /// Waits until everything is written, for `patience` at most. Whether it is.
    fn flush(&self, patience: Duration) -> bool {
        let busy = |waiting: &mut Waiting| waiting.writing || !waiting.bytes.is_empty();
        let waited = self.changed.wait_timeout_while(self.waiting(), patience, busy);
        !waited.unwrap_or_else(|e| e.into_inner()).1.timed_out()
    }
}

/// Writes `lines` to `to`, all at once where it takes them. A write that fails costs the line it
/// was at, as it did when each line was a write of its own. Returns the lines that were lost and
/// whether the last write succeeded.
fn write_lines(to: &mut impl Write, lines: &[u8]) -> (u64, bool) {
    let (mut at, mut lost, mut works) = (0, 0, true);
    while at < lines.len() {
        match to.write(&lines[at..]) {
            Ok(taken) if taken > 0 => (at, works) = (at + taken, true),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            _ => {
                let end = lines[at..].iter().position(|byte| *byte == b'\n');
                at = end.map_or(lines.len(), |end| at + end + 1);
                (lost, works) = (lost + 1, false);
            }
        }
    }
    (lost, to.flush().is_ok() && works)
}

/// Where the subscriber writes its lines: into the queue.
#[derive(Clone)]
pub struct LogQueue(Arc<Shared>);

/// The process's queues, for [`flush`].
static QUEUES: Mutex<Vec<LogQueue>> = Mutex::new(Vec::new());

impl LogQueue {
    /// Starts the thread that takes the log to `to`.
    pub fn start(to: impl Write + Send + 'static) -> io::Result<Self> {
        let shared = Arc::new(Shared::default());
        let thread = shared.clone();
        std::thread::Builder::new()
            .name("ares-log".to_owned())
            .spawn(move || thread.write_to(to))?;
        Ok(Self(shared))
    }

    /// This is a queue the process waits for as it ends.
    pub fn of_the_process(self) -> Self {
        QUEUES.lock().unwrap_or_else(|e| e.into_inner()).push(self.clone());
        self
    }
}

impl Write for LogQueue {
    fn write(&mut self, line: &[u8]) -> io::Result<usize> {
        let mut waiting = self.0.waiting();
        if waiting.bytes.len() + line.len() > MOST {
            waiting.lost += 1;
            return Ok(line.len());
        }
        waiting.bytes.extend_from_slice(line);
        drop(waiting);
        self.0.changed.notify_all();
        Ok(line.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogQueue {
    type Writer = Self;

    fn make_writer(&'a self) -> Self {
        self.clone()
    }
}

/// Waits a moment for the log to be written: before the process ends.
pub fn flush() {
    flush_for(AT_THE_END);
}

/// [`flush`] after an orderly stop, which has the time to wait for a busy drive.
pub fn flush_after_a_stop() {
    flush_for(AFTER_A_STOP);
}

/// Waits for the queues, for `patience` together at most.
fn flush_for(patience: Duration) {
    let until = Instant::now() + patience;
    // Without the lock: a panic may come here twice.
    let queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for queue in queues {
        queue.0.flush(until.saturating_duration_since(Instant::now()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Taken {
        shut: bool,
        bytes: Vec<u8>,
    }

    /// A destination that takes nothing while it is shut.
    #[derive(Clone, Default)]
    struct Pipe(Arc<(Mutex<Taken>, Condvar)>);

    impl Pipe {
        fn shut(&self, shut: bool) {
            self.0.0.lock().unwrap().shut = shut;
            self.0.1.notify_all();
        }
    }

    impl Write for Pipe {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let (taken, changed) = &*self.0;
            let mut taken = changed.wait_while(taken.lock().unwrap(), |taken| taken.shut).unwrap();
            taken.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_destination_that_takes_nothing_holds_no_thread_that_logs() {
        let pipe = Pipe::default();
        pipe.shut(true);
        let mut queue = LogQueue::start(pipe.clone()).unwrap();
        // Each of these would wait for ever if the line were written where it is made.
        for i in 0..100 {
            writeln!(queue, "line {i}").unwrap();
        }
        assert!(!queue.0.flush(Duration::ZERO), "nothing is written yet");
        // What finds no room is lost and counted, whether or not the thread has taken the lines
        // before it.
        let long = vec![b'x'; MOST + 1];
        assert_eq!(queue.write(&long).unwrap(), MOST + 1);
        assert_eq!(queue.0.waiting().lost, 1);
        // It goes on: everything that was queued comes, in order.
        pipe.shut(false);
        assert!(queue.0.flush(Duration::from_secs(60)));
        let written = String::from_utf8(pipe.0.0.lock().unwrap().bytes.clone()).unwrap();
        let expected: String = (0..100).map(|i| format!("line {i}\n")).collect();
        assert_eq!(written, expected);
        assert_eq!(queue.0.waiting().lost, 0);
    }

    #[test]
    fn a_write_that_fails_costs_its_line_and_is_counted() {
        /// Takes ten bytes at a time, and fails at the writes named.
        struct Fails(Vec<usize>, usize, Vec<u8>);
        impl Write for Fails {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.1 += 1;
                if self.0.contains(&self.1) {
                    return Err(io::Error::other("no room"));
                }
                let taken = bytes.len().min(10);
                self.2.extend_from_slice(&bytes[..taken]);
                Ok(taken)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        // Lines of ten bytes: the second is lost, and those after it come.
        let lines: String = (0..5).map(|i| format!("the line{i}\n")).collect();
        let mut to = Fails(vec![2], 0, Vec::new());
        assert_eq!(write_lines(&mut to, lines.as_bytes()), (1, true));
        assert_eq!(String::from_utf8(to.2).unwrap(), lines.replace("the line1\n", ""));
        // Nothing goes any more: every line is counted, and nothing is told of it yet.
        let mut to = Fails((1..10).collect(), 0, Vec::new());
        assert_eq!(write_lines(&mut to, lines.as_bytes()), (5, false));
    }
}
