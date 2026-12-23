//! The runtime pieces of the `deepseek41` model: its sequence state and
//! checkpoint layout, the Engram row feed, the device weights and pools, the
//! scratch frame, the part and the [`DeepSeek41`] model the runtime drives.
//!
//! The minimal runtime runs one CUDA device and one row at a time on the
//! device stream. The routed experts live in the runtime's
//! [`ExpertStore`](ares_runtime::expert_store::ExpertStore) tiers: per-layer
//! slot tables and VRAM slots planned by [`placement::Placement`], a RAM tier
//! within the model's `--ram` limit, and SSD reads through `ares-io` when no
//! tier holds a pick. Each row is one store step whose route record is read
//! back and whose misses are resolved synchronously before the expert kernel
//! (a documented concurrency debt for the first integration). The Engram
//! row table is read through `EngramFeed`/`RowReader` from the GGUF's shard
//! (shard 5 in the real model) with its row cache bounded by `--ram`; the
//! compressed K/V and indexer keys of each page live in the runtime's page
//! pool. The sequence window lives in a converted-entry slot per sequence and
//! layer; the partial compressor inputs, the Engram row windows and the
//! checkpoint layouts are the ones of [`state`] and [`engram`]. Checkpoints
//! carry the converted windows, the partial compressor inputs and the host
//! Engram/window tokens, and the prefix cache shares pages, copies, restores
//! checkpoints and replays cached rows without writing them; the SSD level
//! moves pages and checkpoints through [`part::Part::transfer`]. Every row
//! runs the indexer's scores, candidate mask and top-k selection per source
//! layer and reuses the last selection on the layers that have no indexer
//! source of their own; the selected cells become the compressed attention
//! ranges.

mod device;
pub mod engram;
mod frame;
mod late;
mod load;
mod model;
mod part;
pub mod placement;
mod select;
pub mod state;

#[cfg(test)]
pub(crate) mod test_support;

pub use device::DeepSeek41Device;
pub use frame::Frame;
pub use load::{
    DeviceWeights, LayoutPlan, cache_geometry, key_slot_bytes, page_bytes, plan_layout,
};
pub use model::{DeepSeek41, DeepSeek41Options, OpenError};
pub use part::{Part, runtime_buffers_bytes};
pub use placement::Placement;
