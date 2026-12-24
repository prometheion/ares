//! What one rendering may cost.
//!
//! A chat template comes with a model file, and a file can be hostile or broken: loops inside
//! loops, or a text that doubles with every line, would keep a server busy or eat its memory.
//! So a rendering has a budget. Everything in this module's parent that makes or reads text and
//! lists pays for its size, a loop pays for its items times the size of its body before it
//! runs, and a macro pays for its body at each call. MiniJinja itself bounds how deep macros
//! call each other.
//!
//! The limits are far above what a conversation needs: the longest prompts are a few megabytes,
//! and a template that looks at every earlier message for each message takes its steps for
//! thousands of messages.

use std::cell::Cell;

use minijinja::{Error, ErrorKind};

/// What one rendering has.
#[derive(Clone, Copy)]
pub(super) struct Budget {
    /// The bytes of text and lists it may make and read.
    pub(super) bytes: usize,
    /// The steps it may take. A step is about one operation of a template.
    pub(super) steps: usize,
}

/// What the rendering of a conversation has: 512 MiB and 500 million steps.
pub(super) const CONVERSATION: Budget = Budget { bytes: 512 << 20, steps: 500_000_000 };
/// How deep lists and mappings may lie inside each other. A request's JSON is read to a depth
/// of 128.
const DEPTH: usize = 200;
/// What an item of a list counts as, in bytes.
const ITEM: usize = 24;

thread_local! {
    /// What the rendering on this thread has left. A rendering runs on one thread and starts no
    /// other.
    static LEFT: Cell<Budget> = const { Cell::new(Budget { bytes: 0, steps: 0 }) };
}

/// Starts a rendering on this thread that has `budget`.
pub(super) fn start(budget: Budget) {
    LEFT.set(budget);
}

fn exhausted(what: &str) -> Error {
    Error::new(ErrorKind::InvalidOperation, format!("the template {what} than one prompt may"))
}

/// Pays for `count` bytes of text, before they are made.
#[inline]
pub(super) fn bytes(count: usize) -> Result<(), Error> {
    let left = LEFT.get();
    let bytes = left.bytes.checked_sub(count).ok_or_else(|| exhausted("makes more text"))?;
    LEFT.set(Budget { bytes, ..left });
    Ok(())
}

/// Pays for `count` items of a list, before they are made.
pub(super) fn items(count: usize) -> Result<(), Error> {
    bytes(count.saturating_mul(ITEM))
}

/// Pays for `count` steps, before they are taken.
#[inline]
pub(super) fn steps(count: usize) -> Result<(), Error> {
    let left = LEFT.get();
    let steps = left.steps.checked_sub(count).ok_or_else(|| exhausted("takes more steps"))?;
    LEFT.set(Budget { steps, ..left });
    Ok(())
}

/// Pays for a look at one value inside another. A list that holds one list twice, which holds
/// one twice, and so on, is small and has no end of values to look at.
#[inline]
pub(super) fn visit() -> Result<(), Error> {
    steps(16)
}

/// Fails where a value lies in more than [`DEPTH`] lists and mappings, `depth` of them.
pub(super) fn depth(depth: usize) -> Result<(), Error> {
    if depth <= DEPTH {
        return Ok(());
    }
    let what = format!("a value is nested more than {DEPTH} levels deep");
    Err(Error::new(ErrorKind::InvalidOperation, what))
}
