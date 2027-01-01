//! Addresses in device memory.

/// An address in device memory.
///
/// This is a plain number: holding one proves nothing about the memory behind
/// it, which is why the calls that take raw addresses are `unsafe` and the
/// bounds-checked calls live on the device layer's buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DevicePtr(pub(crate) u64);

impl DevicePtr {
    pub const NULL: DevicePtr = DevicePtr(0);

    /// The address `raw` (what [`DevicePtr::as_raw`] gave).
    pub const fn from_raw(raw: u64) -> DevicePtr {
        DevicePtr(raw)
    }

    /// The address `bytes` further on.
    pub fn offset(self, bytes: u64) -> DevicePtr {
        DevicePtr(self.0 + bytes)
    }

    pub fn as_raw(self) -> u64 {
        self.0
    }
}
