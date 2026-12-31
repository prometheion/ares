//! Refusals of the shared plain data.

/// A value the shared plain data refused, in its own words.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{what}: {detail}")]
pub struct Invalid {
    pub what: &'static str,
    pub detail: String,
}

impl Invalid {
    pub fn new(what: &'static str, detail: impl Into<String>) -> Self {
        Self { what, detail: detail.into() }
    }
}
