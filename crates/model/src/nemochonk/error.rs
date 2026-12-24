use crate::files::FileError;

/// Why a `nemochonk` model could not be configured, loaded or run.
///
/// Every variant names the key or tensor that is wrong, so that a damaged or
/// unexpected file can be diagnosed from the message alone.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file does not hold what the architecture reads: a key or a
    /// tensor, named.
    #[error(transparent)]
    File(#[from] FileError),
    /// The keys are individually fine but do not describe a model.
    #[error("inconsistent configuration: {what}")]
    Inconsistent {
        /// Which relation between the values does not hold.
        what: String,
    },
    /// A matrix that mixes the residual streams with each other. Every stream
    /// keeps a share of itself alone in the published models.
    #[error(
        "tensor '{name}' mixes the residual streams (a value beside the diagonal is {value}): \
         this implementation keeps each stream apart"
    )]
    MixedStreams {
        /// The name of the matrix.
        name: String,
        /// Its first value beside the diagonal that is not 0.
        value: f32,
    },
    /// A file of the model's MTP block alone where the model was asked for.
    #[error("the file holds the MTP block alone (layer {layer}), not the model")]
    BlockAlone {
        /// The layer the file holds.
        layer: usize,
    },
    /// A file without an MTP block where one was asked for.
    #[error("the file holds no MTP block (nemochonk.nextn_predict_layers)")]
    NoBlock,
    /// An MTP block whose file describes another model than the one it is for.
    #[error("the MTP block is of another model: its file describes {what} differently")]
    OtherModel {
        /// What differs.
        what: &'static str,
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
    #[error("cells up to {end} are past the trained context of {limit}")]
    Context {
        /// The cell after the last row of the window.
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
    #[error("the window starts at cell {window}, the state is at {state}")]
    WindowPosition {
        /// The cell of the window's first row.
        window: usize,
        /// The cell count of the state.
        state: usize,
    },
}

/// The result type of this module.
pub type Result<T> = std::result::Result<T, Error>;
