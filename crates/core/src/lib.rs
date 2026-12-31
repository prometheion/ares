//! Types shared by every crate of the engine.
//!
//! This crate has no knowledge of devices, files or models. It holds the
//! vocabulary the other crates agree on: the element types a tensor can have
//! ([`GgmlType`]), what the experts of a mixture compute ([`experts`]) and
//! its recurrent blocks ([`recurrent`]), byte quantities ([`units`]), the memory accounting that
//! makes "does it fit" a question answered before anything is allocated
//! ([`ledger`]) and the one timing loop of the measurements at load ([`timing`]).

pub mod experts;
pub mod ggml_type;
pub mod ledger;
pub mod memory;
pub mod recurrent;
pub mod timing;
pub mod units;

pub use experts::{Activation, BiasOn, ExpertForm, RouterForm, Score};
pub use ggml_type::GgmlType;
pub use ledger::{Ledger, LedgerError};
pub use memory::DevicePtr;
pub use recurrent::{GatedNorm, LayerForms, OutputGate, RecurrentForm, RecurrentShape};
