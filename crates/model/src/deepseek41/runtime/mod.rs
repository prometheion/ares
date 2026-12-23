//! The runtime pieces of the `deepseek41` model: its sequence state and
//! checkpoint layout, the Engram row feed, the device weights and pools, the
//! scratch frame, the part and the [`DeepSeek41`] model the runtime drives.
//!
//! The minimal runtime runs one CUDA device and one row at a time on the
//! device stream, with every routed expert in VRAM (one slot per expert) and
//! the compressed K/V and indexer keys of each page in the runtime's page
//! pool. The sequence window lives in a converted-entry slot per sequence and
//! layer; the partial compressor inputs, the Engram row windows and the
//! checkpoint layouts are the ones of [`state`] and [`engram`]. A row sees all
//! compressed cells while there are at most `top_k` of them; the indexer's
//! top-k selection for longer contexts is computed by the kernels but its
//! chosen cells are not yet turned into the attention kernel's range list
//! (see the error named in [`part::Part::enqueue`]).

mod device;
pub mod engram;
mod frame;
mod load;
mod model;
mod part;
pub mod state;

#[cfg(test)]
mod test_support;

pub use device::DeepSeek41Device;
pub use frame::Frame;
pub use load::{
    DeviceWeights, LayoutPlan, cache_geometry, key_slot_bytes, page_bytes, plan_layout,
};
pub use model::{DeepSeek41, DeepSeek41Options, OpenError};
pub use part::Part;
