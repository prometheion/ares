//! Deciding what each step of the engine computes.
//!
//! The engine runs in steps. A step pushes a batch of token rows through
//! every layer once. The rows of a step need not have anything in common:
//! a step can carry the next token of three conversations, the drafts of one
//! of them for verification, and a slice of somebody's long prompt. Batch
//! shape is data, not structure, so no step is more expensive to set up than
//! another.
//!
//! This crate holds the decisions, as plain functions over numbers, with no
//! device and no model in sight:
//!
//! - [`plan`] composes a step from what the sequences want ([`Want`]), giving
//!   generating sequences their newest token first, then drafts, and prompts
//!   the rest.
//! - [`Share`] decides whether the next step is a round of generation or a
//!   piece of prompt, so that generation keeps a chosen rate while a long
//!   prompt is read and the prompt gets the rest of the time, and a short one
//!   is read at once.
//! - [`PriceTable`] is what a step costs by its rows, as a table (the weight
//!   kernels take their rows in launches, so the price has edges), measured on
//!   the devices at load and kept true by the steps that run (a late step
//!   moves nothing, and a size that has not run for long is tried again), with
//!   a term for the cells the rows read, from what the steps that ran took
//!   beyond the load's price of their rows. Rounds and steps for prompts have a
//!   table each.
//! - [`Acceptance`] is how often a drafter's drafts are accepted, per
//!   position, for a sequence, starting from what the engine has seen.
//!   [`choose`] picks, for the whole step, whose drafts go into each
//!   sequence's window and how many, by the expected tokens per millisecond,
//!   over chains or trees of drafts ranked by their path chance ([`Offer`]).
//!   [`Confidence`] is how often a draft is accepted by the probability its
//!   drafter gave it, and [`Confidence::need`] the bar a chain is cut by as it is made:
//!   the same rule, with the chances of the drafts it has.
//! - [`NgramCorpus`] and [`NgramDrafter`] propose drafts by continuing the
//!   longest earlier occurrence of the current text, in any sequence: one
//!   suffix automaton over everything the engine has read and written, with
//!   a confidence per proposed token. This is what makes copying (file
//!   edits, quoted code, a document sent again) several times faster than
//!   generating.
//! - [`Admission`] decides who runs, who waits and who gives way: pages are
//!   claimed per step, a reservation covers the output that is expected, a
//!   request that does not fit waits, and a step's claims are settled against
//!   a copy of the counters.

mod admission;
mod confidence;
mod draft;
mod drafting;
mod ngram;
mod plan;
mod price;
mod share;
mod timing;
mod window;

pub use admission::{Admission, AdmissionConfig, Arrival, Claims, ExceedsPool, Outcome, PoolView};
pub use confidence::{BINS as CONFIDENCE_BINS, Confidence, links_made};
pub use draft::{Acceptance, BELIEF};
pub use drafting::{Drafting, NGRAM, UNASKED_SEQUENCE};
pub use ngram::{NgramConfig, NgramCorpus, NgramDrafter, NgramMatch, NgramNode};
pub use plan::{Limits, Part, PartKind, Plan, Request, SeqId, Want, next_alone, plan};
pub use price::{Curve, Estimate, OLD as PRICE_OLD, PriceTable};
pub use share::{BEHIND_OWED, Pending, Ready, Share, Standing, Turn};
pub use timing::Load;
pub use window::{Choice, Offer, Prices, Wish, choose, rate};
