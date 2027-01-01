//! Paths between the devices of a split (`ares_cuda::Mesh`, `ares_cuda::Lane`): the sum of
//! partial results across devices, the slots a model's own merge reads its peers' parcels
//! from, the pushed sums of a few rows, and the hand-over of a layer split.
//!
//! Vulkan has the hand-over only (`ares_vulkan::Mesh`, `ares_vulkan::Lane`); the sum, the
//! slots of a mesh and the pushed sums are not built there, and a mesh refuses them by name
//! ([`Mesh::sum_f32`], [`Mesh::with_slots`]) or has none ([`Mesh::push`]).

use std::time::Duration;

use crate::{DevicePtr, Gpu, PushSlot, Result};

/// The sums across the devices of a split, with `ares_cuda::Mesh`'s methods and contracts.
///
/// # Safety
///
/// Every `unsafe` method has the contract of the `ares-cuda` method of its name.
#[allow(clippy::missing_safety_doc)]
pub trait Mesh<B: Gpu>: Send + Sync + std::fmt::Debug + Sized {
    /// A mesh over `devices` whose sums take up to `max_values` f32 values, over the best
    /// route the devices have.
    fn new(devices: &[B::Device], max_values: u32) -> Result<Self>;
    /// The mesh with `slots` slots of `slot_bytes` bytes for every device's parcels.
    fn with_slots(self, slots: u32, slot_bytes: u64) -> Result<Self>;
    /// The bytes of device memory the mesh holds on device `rank`.
    fn device_bytes(&self, rank: usize) -> u64;
    /// Lets go of the kernels that wait on a device for a peer's flag.
    fn release_waiters(&self) -> Result<()>;
    /// [`Mesh::release_waiters`] until `stream` has run what it holds, or `patience` ran out
    /// (false).
    fn release_waiters_until_idle(&self, stream: &B::Stream, patience: Duration) -> Result<bool>;
    unsafe fn sum_f32(&self, streams: &[&B::Stream], partials: &[DevicePtr], n: u32) -> Result<()>;
    /// The bytes one pushed sum may write per device; 0 without a push path.
    fn push_bytes(&self) -> u64;
    /// The next pushed sum of device `rank`; `None` without a push path.
    fn push(&self, rank: usize) -> Option<PushSlot>;
    fn slots(&self) -> u32;
    fn slot_bytes(&self) -> u64;
    fn outbox(&self, rank: usize, stream: &B::Stream, slot: u32) -> Result<DevicePtr>;
    unsafe fn post(&self, rank: usize, stream: &B::Stream, slot: u32, bytes: u64) -> Result<()>;
    unsafe fn arrive(&self, rank: usize, stream: &B::Stream, slot: u32) -> Result<DevicePtr>;
    fn consumed(&self, rank: usize, stream: &B::Stream, slot: u32) -> Result<()>;
}

/// The hand-over from one device of a layer split to the next, with `ares_cuda::Lane`'s
/// methods and contracts.
///
/// # Safety
///
/// Every `unsafe` method has the contract of the `ares-cuda` method of its name.
#[allow(clippy::missing_safety_doc)]
pub trait Lane<B: Gpu>: Send + Sync + std::fmt::Debug + Sized {
    fn new(mesh: &B::Mesh, from: usize, to: usize, slots: u32, max_values: u32) -> Result<Self>;
    /// The bytes of device memory the lane holds, on the receiving device.
    fn device_bytes(&self) -> u64;
    unsafe fn send_f32(&self, sender: &B::Stream, src: DevicePtr, n: u32) -> Result<B::Parcel>;
    unsafe fn receive(&self, receiver: &B::Stream, parcel: &B::Parcel) -> Result<DevicePtr>;
    fn release(&self, receiver: &B::Stream, parcel: B::Parcel) -> Result<()>;
}
