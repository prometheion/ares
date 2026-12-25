//! The recurrent and attention halves of a layer as the mixture's part runs them, between its reads
//! and writes of the residual's streams (`mixture/part.rs`), which exchange them with a peer where
//! two devices share a layer. What a half computes is `pipeline/halves.rs`'s, the same in both
//! pipelines over their parts' operations.

use ares_runtime::ModelError;

use crate::pipeline::halves::{self as shared, Ops};
use crate::pipeline::weights::{AttentionW, RecurrentW};

/// The recurrent or attention half of a layer on a part, with where its state lies there.
pub(crate) enum Core<'w, P: Ops> {
    Recurrent(&'w RecurrentW, P::RecurrentAt),
    Attention(&'w AttentionW, P::AttentionAt),
}

/// The recurrent or attention half of a layer into the part's partial rows, from the input
/// its read prepared.
pub(crate) fn core<P: Ops>(
    part: &mut P,
    env: &P::Env<'_>,
    core: Core<'_, P>,
) -> Result<(), ModelError> {
    match core {
        Core::Recurrent(w, at) => shared::recurrent(part, env, w, &at),
        Core::Attention(w, at) => shared::attend(part, env, w, &at, false),
    }
}

/// The keys of an attention layer alone, its values and its indexer's keys, for rows that
/// read nothing: what a draft block does to follow the model.
pub(crate) fn follow<P: Ops>(
    part: &mut P,
    env: &P::Env<'_>,
    a: &AttentionW,
    at: P::AttentionAt,
) -> Result<(), ModelError> {
    shared::attend(part, env, a, &at, true)
}
