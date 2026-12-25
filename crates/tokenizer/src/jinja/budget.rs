//! What one rendering may cost.
//!
//! A chat template comes with a model file, and a file can be hostile or broken: loops inside
//! loops, or a text that doubles with every line, would keep a server busy or eat its memory.
//! So a rendering has a budget. Everything in this module's parent that makes or reads text,
//! lists and mappings pays for their size before it does, a loop pays for its items times the
//! size of its body before it runs, and a macro pays for its body at each call. MiniJinja itself
//! bounds how deep macros call each other. What MiniJinja does without asking this module takes
//! the time of one step whatever the values are; [`super::translate`](mod@super::translate) sees
//! to that.
//!
//! What was paid for is not given back when a value is dropped, so the bytes bound what a
//! rendering holds at any moment. They count the values as they lie in memory; a text or a list
//! exists twice for the moment in which it is copied into place, so the process may grow by
//! about twice the limit.
//!
//! The limits are far above what a conversation needs: the longest prompts are a few megabytes,
//! and a template that looks at every earlier message for each message takes its steps for
//! thousands of messages.

use std::cell::Cell;

use minijinja::value::ValueKind;
use minijinja::{Error, ErrorKind, Value};

use super::functions::unsupported;

/// What one rendering has.
#[derive(Clone, Copy)]
pub(super) struct Budget {
    /// The bytes of text, lists and mappings it may make.
    pub(super) bytes: usize,
    /// The steps it may take. A step is about one operation of a template, or 16 bytes read.
    pub(super) steps: usize,
}

/// What the rendering of a conversation has: 512 MiB and 500 million steps.
pub(super) const CONVERSATION: Budget = Budget { bytes: 512 << 20, steps: 500_000_000 };
/// How deep lists and mappings may lie inside each other. A request's JSON is read to a depth
/// of 128.
const DEPTH: usize = 200;
/// What an item of a list takes, in bytes.
pub(super) const ITEM: usize = 24;
/// What an entry of a mapping takes: key, value, hash and its place in the table.
const ENTRY: usize = 80;
/// What a list or a mapping takes beside its items.
const OBJECT: usize = 160;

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
    let why = "the conversation is too long for it, or it has no end";
    let what = format!("the template {what} than one prompt may: {why}");
    Error::new(ErrorKind::InvalidOperation, what)
}

/// Pays for `count` bytes of text, before they are made.
#[inline]
pub(super) fn bytes(count: usize) -> Result<(), Error> {
    let left = LEFT.get();
    let bytes = left.bytes.checked_sub(count).ok_or_else(|| exhausted("makes more text"))?;
    LEFT.set(Budget { bytes, ..left });
    Ok(())
}

/// Pays for room for `count` items of a list.
pub(super) fn items(count: usize) -> Result<(), Error> {
    bytes(count.saturating_mul(ITEM))
}

/// Pays for a list of `count` items.
pub(super) fn list(count: usize) -> Result<(), Error> {
    bytes(count.saturating_mul(ITEM).saturating_add(OBJECT))
}

/// Pays for a mapping of `count` entries.
pub(super) fn mapping(count: usize) -> Result<(), Error> {
    bytes(count.saturating_mul(ENTRY).saturating_add(OBJECT))
}

/// Pays for `count` steps, before they are taken.
#[inline]
pub(super) fn steps(count: usize) -> Result<(), Error> {
    let left = LEFT.get();
    let steps = left.steps.checked_sub(count).ok_or_else(|| exhausted("takes more steps"))?;
    LEFT.set(Budget { steps, ..left });
    Ok(())
}

/// Pays for reading `count` bytes of text.
#[inline]
pub(super) fn read(count: usize) -> Result<(), Error> {
    steps(1 + count / 16)
}

/// Pays for a look at one value inside another. A list that holds one list twice, which holds
/// one twice, and so on, is small and has no end of values to look at.
#[inline]
pub(super) fn visit() -> Result<(), Error> {
    steps(16)
}

/// Pays for sorting by `keys`.
pub(super) fn sort<'a>(keys: impl ExactSizeIterator<Item = &'a Value>) -> Result<(), Error> {
    // Each round of a sort compares every key about once.
    let rounds = keys.len().max(1).ilog2() as usize + 1;
    let sizes: usize = keys.map(|key| 1 + key.as_str().map_or(0, str::len) / 16).sum();
    steps(sizes.saturating_mul(rounds))
}

/// Pays for finding `key` in a mapping, and says whether it can be one. A list or a mapping
/// cannot, as in Python: to find it, all that is in it would be read. Nor can a number that is
/// none, or a whole one past 64 bits: all of these would fall into the same place of the table.
pub(super) fn key(key: &Value) -> Result<bool, Error> {
    read(key.as_str().map_or(0, str::len))?;
    Ok(match key.kind() {
        ValueKind::Number if key.is_integer() => i64::try_from(key.clone()).is_ok(),
        ValueKind::Number => f64::try_from(key.clone()).is_ok_and(|key| !key.is_nan()),
        _ => key.as_object().is_none(),
    })
}

/// Fails where a value holds more than [`DEPTH`] lists and mappings inside each other, `depth`
/// of them. A deeper one could not be dropped.
pub(super) fn depth(depth: usize) -> Result<(), Error> {
    if depth <= DEPTH {
        return Ok(());
    }
    let what = format!("a value nested more than {DEPTH} levels deep");
    Err(unsupported(what))
}
