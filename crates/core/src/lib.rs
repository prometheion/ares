//! Types shared by every crate of the engine.
//!
//! This crate has no device layer, file reader or model. It holds the vocabulary the other crates
//! agree on: the element types a tensor can have ([`GgmlType`]), what the experts of a mixture
//! compute ([`experts`]) and its recurrent blocks ([`recurrent`]), the plain data of a step shared
//! by the CUDA and Vulkan layers ([`layers`], [`attention`], [`dflash`], [`sampler`], [`tower`])
//! and device addresses ([`memory`]), byte quantities ([`units`]), the memory accounting that makes
//! "does it fit" a question answered before anything is allocated ([`ledger`]) and the one timing
//! loop of the measurements at load ([`timing`]).

pub mod attention;
pub mod checksum;
pub mod dflash;
pub mod error;
pub mod experts;
pub mod ggml_type;
pub mod layers;
pub mod ledger;
pub mod memory;
pub mod recurrent;
pub mod sampler;
pub mod timing;
pub mod tower;
pub mod units;

pub use attention::{
    ATTN_STATUS_DIRECT_MEAN, ATTN_STATUS_NONFINITE, ATTN_STATUS_OVERFLOW, AttnItem, AttnRow,
    CacheFormat, CacheGeometry, ENTRY_CELLS, FAR_ENTRY, ITEM_CAUSAL, ITEM_CONVERTED, ITEM_FINAL,
    ITEM_SKIP, ITEM_SLIDING, ITEM_TENSOR, PlanLayout,
};
pub use dflash::{
    DFLASH_HEAD_DIM, DFLASH_MAX_BLOCK, DFLASH_MAX_RANK, DFLASH_MAX_TOP_K, DflashSelect, DflashSeq,
    DflashTreeNode, Ring, Selector,
};
pub use error::Invalid;
pub use experts::{Activation, BiasOn, ExpertForm, RouterForm, Score};
pub use ggml_type::GgmlType;
pub use layers::{
    AttentionShape, CommitSet, EmbedRows, KeptRows, NormKind, RopeParams, RopeYarn, Segment,
    StateFormat, StepDims, StepRecord, StreamRead, Wire, partial_wire_bytes,
};
pub use ledger::{Ledger, LedgerError};
pub use memory::DevicePtr;
pub use recurrent::{GatedNorm, LayerForms, OutputGate, RecurrentForm, RecurrentShape};
pub use sampler::{Descent, PassMode, Phase, SAMPLE_MAX_VOCAB, SampleStep};
pub use tower::{HeadShape, PositionGrid};
