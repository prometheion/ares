//! From the contributor's `crates/model/src/deepseek41/error.rs` (ghasty3, #555, commit
//! b0ad555b), kept to what the description needs.

use crate::files::FileError;

/// Why a `deepseek41` model could not be configured or loaded.
///
/// Every variant names the key or tensor that is wrong, so that a damaged or
/// unexpected file can be diagnosed from the message alone.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file does not hold what the architecture reads: a key or a tensor,
    /// named.
    #[error(transparent)]
    File(#[from] FileError),
    /// The keys are individually fine but do not describe a model.
    #[error("inconsistent configuration: {what}")]
    Inconsistent {
        /// Which relation between the values does not hold.
        what: String,
    },
}

/// The result type of this module.
pub type Result<T> = std::result::Result<T, Error>;
