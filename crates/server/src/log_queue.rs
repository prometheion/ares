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
//! goes on. The process waits for the queue as it ends ([`flush`]).

use std::io::{self, Write};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use tracing_subscriber::fmt::MakeWriter;

/// The most bytes of lines that wait.
const MOST: usize = 4 << 20;

/// How long the end of the process waits for a destination that takes nothing.
const AT_THE_END: Duration = Duration::from_secs(5);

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
        loop {
            let mut waiting = self.waiting();
            waiting.writing = false;
            self.changed.notify_all();
            while waiting.bytes.is_empty() && waiting.lost == 0 {
                waiting = self.changed.wait(waiting).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::swap(&mut waiting.bytes, &mut taken);
            waiting.writing = true;
            let lost = std::mem::take(&mut waiting.lost);
            drop(waiting);
            // Nobody is left to tell of a log that cannot be written.
            let _ = to.write_all(&taken).and_then(|()| to.flush());
            taken.clear();
            if lost > 0 {
                tracing::warn!("{lost} lines of the log were lost: its destination took none");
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

/// Where the subscriber writes its lines: into the queue.
#[derive(Clone)]
pub struct LogQueue(Arc<Shared>);

/// The process's queue, for [`flush`].
static QUEUE: OnceLock<LogQueue> = OnceLock::new();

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

    /// This is the queue the process waits for as it ends.
    pub fn of_the_process(self) -> Self {
        QUEUE.get_or_init(|| self).clone()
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
    if let Some(queue) = QUEUE.get() {
        queue.0.flush(AT_THE_END);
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
}
