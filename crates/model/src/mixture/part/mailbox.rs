//! The host route of the exchange of devices that share every layer.
//!
//! With peer access a part's kernels write what they send straight into the peer's memory (its
//! [`Ports`]) and set flags there, which the peer's kernels wait for. Without it (consumer
//! cards on a driver without peer access) every part that receives has a **mailbox**: page-locked
//! host memory mapped for every device, laid out like its ports (a mixer's exchange buffer
//! with a region per worker). The peer's kernels write into
//! the mailbox, unchanged but for the address; the receiving part enqueues a relay
//! (`Q4Kernels::relay`) right in front of each kernel that waits, which waits for the
//! mailbox's flags, carries the data to the port the kernel reads and sets the port's flags.
//! The kernels behind it find what they wait for as if the peer had written it there; the same
//! values cross, so the bits are the peer route's.
//!
//! It is `ares_gpu::Route::Host` for the mixture, the rule of [`ares_gpu::Route::between`]
//! that the dense pipeline's mesh follows as well.

use ares_runtime::ModelError;

use crate::blocks::invalid;

use super::Ports;
use super::frame::Frame;
use crate::mixture::backend::prelude::*;
use ares_gpu::Cuda;

/// Where a peer's kernels write to a part without peer access: page-locked host memory both
/// devices reach, with the part's ports laid out in it.
pub(in crate::mixture) struct Mailbox<B: MixtureGpu = Cuda> {
    buffer: B::PinnedBuffer,
    ports: Ports,
}

impl<B: MixtureGpu> std::fmt::Debug for Mailbox<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mailbox").field("bytes", &self.buffer.len()).finish()
    }
}

/// The places of a mailbox: the flags and the partial output as in the exchange buffer, then
/// the mixed input of a recurrent half, a wide step's rows, the input of a mixture of experts
/// and a route record, each once (a layer's arrives after the layer before it was carried on).
struct Places {
    m: u64,
    raw: u64,
    acts: u64,
    records: u64,
    len: u64,
}

impl Places {
    fn of(f: &Frame) -> Self {
        let m = f.x_bytes.next_multiple_of(64);
        let raw = m + f.act_stride;
        let acts = raw + f.m_raw_bytes.next_multiple_of(64);
        let records = acts + f.act_stride;
        Self { m, raw, acts, records, len: records + f.record_stride }
    }
}

impl<B: MixtureGpu> Mailbox<B> {
    /// The bytes of the mailbox of a part of `f`'s layout; 0 for a part that holds whole
    /// layers.
    pub(in crate::mixture) fn bytes(f: &Frame) -> u64 {
        if f.x_bytes == 0 { 0 } else { Places::of(f).len }
    }

    /// The mailbox of a part of `f`'s layout on `device`, cleared.
    pub(in crate::mixture) fn new(device: &B::Device, f: &Frame) -> Result<Self, ModelError> {
        let places = Places::of(f);
        let (buffer, at) = B::mapped_pinned(device, places.len as usize)?;
        let flags = u64::from(f.x_flags) * 4;
        let ports = Ports {
            flags: at,
            record_flag: at.offset(flags - 4),
            partial: at.offset(flags.next_multiple_of(64)),
            m: at.offset(places.m),
            raw: at.offset(places.raw),
            acts: at.offset(places.acts),
            act_stride: 0,
            records: at.offset(places.records),
            record_stride: 0,
        };
        Ok(Self { buffer, ports })
    }

    /// Where the peer's kernels write to the part.
    pub(in crate::mixture) fn ports(&self) -> Ports {
        self.ports
    }

    /// The flags of the mailbox as the host writes them (`n` `u32` from byte `at`, a region of
    /// the exchange buffer), to let go of a relay whose peer will not come.
    pub(in crate::mixture) fn host_flags(&self, at: u64, n: u32) -> Result<HostFlags, ModelError> {
        if !at.is_multiple_of(4) || at as usize + n as usize * 4 > self.buffer.len() {
            return Err(invalid(format!("{n} flags of a mailbox at byte {at}")));
        }
        // SAFETY: inside the buffer (checked above).
        let ptr = unsafe { self.buffer.as_ptr().add(at as usize) }.cast_mut().cast();
        Ok(HostFlags { ptr, n })
    }
}

/// A mailbox's flags as the host writes them. The mailbox lives as long as its part, which
/// outlives the exit that holds these ([`super::super::flow::Exit`]).
#[derive(Clone, Copy, Debug)]
pub(in crate::mixture) struct HostFlags {
    ptr: *mut u32,
    n: u32,
}

// SAFETY: the flags are page-locked memory that only the devices' kernels and this writer touch,
// word by word.
unsafe impl Send for HostFlags {}

impl HostFlags {
    /// Writes every flag with `number`.
    ///
    /// # Safety
    ///
    /// The mailbox the flags are of must be alive.
    pub(in crate::mixture) unsafe fn write(&self, number: u32) {
        for i in 0..self.n as usize {
            // SAFETY: `i < n` flags of the mailbox (`Mailbox::host_flags`), alive (the caller's).
            unsafe { self.ptr.add(i).write_volatile(number) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}
