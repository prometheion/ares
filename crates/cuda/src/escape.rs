//! Letting go of the kernels that wait on a device for a flag another device writes.

use crate::device::Device;
use crate::error::{Error, Result};
use crate::memory::{DevicePtr, PinnedBuffer};
use crate::stream::Stream;

/// Writes a device's flags (one `u32` each) from the host while kernels on the device wait for
/// them: for the kernels whose peer will not come, because a thread failed or a step stood
/// still. The write is a copy over a stream of its own from page-locked memory, which needs
/// nothing that the waiting kernels hold.
pub struct Escape {
    stream: Stream,
    values: PinnedBuffer,
}

impl std::fmt::Debug for Escape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Escape").field("flags", &(self.values.len() / 4)).finish_non_exhaustive()
    }
}

impl Escape {
    /// The escape of `flags` flags of `device`.
    pub fn new(device: &Device, flags: usize) -> Result<Self> {
        if flags == 0 {
            return Err(Error::Invalid { what: "escape", detail: "no flags".into() });
        }
        Ok(Self { stream: Stream::new(device, 0)?, values: PinnedBuffer::new(device, flags * 4)? })
    }

    /// Writes every flag of those at `flags` with `number`, and waits for the write alone. A
    /// kernel waits while its flag is behind its token (the difference as a signed number), so
    /// a number some 2^30 ahead of every token lets them all go. What a peer's kernels that run
    /// later write over it holds again: the caller repeats this until the peer has run dry.
    ///
    /// # Safety
    ///
    /// `flags` must address as many `u32` as the escape was made for on its device, alive
    /// until this returns.
    pub unsafe fn write(&mut self, flags: DevicePtr, number: u32) -> Result<()> {
        for word in self.values.as_chunks_mut::<4>().0 {
            *word = number.to_le_bytes();
        }
        // SAFETY: the pinned buffer holds as many bytes as the flags (the caller's guarantee)
        // and stays unchanged until the stream has synchronised, which is below.
        unsafe { self.stream.copy_from_host(flags, self.values.as_ptr(), self.values.len())? };
        self.stream.synchronize()
    }
}
