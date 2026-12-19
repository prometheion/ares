use crate::files::FileError;

/// Why a `muse-glimmer` model could not be configured, loaded or run.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file does not hold what the architecture reads: a key or a tensor, named.
    #[error(transparent)]
    File(#[from] FileError),
    /// The keys are individually fine but do not describe a model.
    #[error("inconsistent configuration: {what}")]
    Inconsistent {
        /// Which relation between the values does not hold.
        what: String,
    },
    /// A token id that is not in the vocabulary.
    #[error("token {token} is outside the vocabulary of {n_vocab}")]
    Token {
        /// The id.
        token: u32,
        /// The size of the vocabulary.
        n_vocab: usize,
    },
    /// A window that would run past the context the model was trained for.
    #[error("positions up to {end} are past the trained context of {limit}")]
    Context {
        /// The position after the last row of the window.
        end: usize,
        /// The trained context.
        limit: usize,
    },
    /// A window without rows.
    #[error("a window needs at least one token")]
    NoTokens,
    /// A commit of more rows than the window has.
    #[error("{accepted} rows cannot be accepted from a window of {rows}")]
    Accepted {
        /// The number of rows asked for.
        accepted: usize,
        /// The number of rows the window has.
        rows: usize,
    },
    /// A window committed to a state that is not where the window started.
    #[error("the window starts at position {window}, the state is at {state}")]
    WindowPosition {
        /// The position of the window's first row.
        window: usize,
        /// The position of the state.
        state: usize,
    },
}

/// The result type of this crate.
pub type Result<T> = std::result::Result<T, Error>;
