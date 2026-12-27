//! One pool of memory: a device whose memory is the system's (an integrated GPU, #207).
//!
//! What such a device holds, the weights, the experts' slots, K and V, is RAM, and so is what the
//! engine page-locks beside it: the step buffers, K and V beyond the near pages, the tier of
//! experts, the prompt cache. The driver says of its heap what the machine has available, and the
//! machine says the same of its RAM, so a plan that took each for itself would take the same
//! memory twice. Here it is counted once:
//!
//! - The pool is what the machine has available less the headroom the engine leaves it, and no
//!   more than the driver allows ([`Pool::of`]).
//! - The device may take it but for the host's share: `--ram` where it is named, at most half of
//!   the pool, else a quarter. `--vram` names the device's part itself.
//! - What the device leaves is the host's, also beyond its share: once the model is on the device
//!   the engine page-locks at most the pool less what the device took ([`Pool::left`]). Before
//!   that the plan reckons with the size of the model's file.
//!
//! So a mixture whose experts fit the device's part has all of them in slots, and its tier in RAM
//! wants none ([`ares_model::mixture`]: a tier is planned with the experts that no slot holds).

use ares_core::units::Bytes;

/// The share of the pool kept for the host's side where `--ram` names none.
const HOST_SHARE: u64 = 4;

/// The memory a device and the host share, as a load found it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pool {
    /// What the engine may take of it, on the device and page-locked together.
    pub(crate) bytes: u64,
    /// What of it is kept for the host's side.
    pub(crate) host: u64,
}

impl Pool {
    /// The pool of `device`; `None` where its memory is its own. `ram` is `--ram`.
    pub(crate) fn of(device: &ares_vulkan::Device, ram: Option<u64>) -> Option<Self> {
        if !device.unified_memory() {
            return None;
        }
        let free = device.mem_info().ok()?.free;
        let machine = super::ram::machine();
        let available = machine.available().map(|a| a.saturating_sub(machine.headroom()));
        Some(Self::new(free, available, ram))
    }

    /// The pool where the driver allows `free` and the machine has `available` less its headroom,
    /// where it says.
    fn new(free: u64, available: Option<u64>, ram: Option<u64>) -> Self {
        let bytes = available.map_or(free, |available| free.min(available));
        let host = ram.map_or(bytes / HOST_SHARE, |ram| ram.min(bytes / 2));
        Self { bytes, host }
    }

    /// What a plan may take of the device.
    pub(crate) fn device(&self) -> u64 {
        self.bytes - self.host
    }

    /// What the engine may page-lock beside `taken` bytes on the device: at least the host's
    /// share before the model is there, where `taken` is what it is reckoned to take.
    pub(crate) fn left(&self, taken: u64) -> u64 {
        self.bytes.saturating_sub(taken)
    }

    /// The pool, for the log.
    pub(crate) fn why(&self) -> String {
        format!(
            "its memory is the machine's RAM, one pool of {} for the device and what the engine \
             page-locks",
            Bytes(self.bytes)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_device_and_the_host_divide_one_pool() {
        // An Arrow Lake iGPU on a machine of 62 GiB with 58 available: the driver allows nine
        // tenths, and the headroom comes off the machine's count.
        let pool = Pool::new(52 * GIB, Some(56 * GIB), None);
        assert_eq!((pool.bytes, pool.host, pool.device()), (52 * GIB, 13 * GIB, 39 * GIB));
        // A model of 20 GiB there leaves the host more than its share, and both together are the
        // pool.
        assert_eq!(pool.left(20 * GIB), 32 * GIB);
        assert_eq!(pool.left(pool.device()), pool.host);
        // A machine whose headroom is the tighter bound, and one that says nothing.
        assert_eq!(Pool::new(14 * GIB, Some(12 * GIB), None).bytes, 12 * GIB);
        assert_eq!(Pool::new(14 * GIB, None, None).bytes, 14 * GIB);
    }

    #[test]
    fn a_named_limit_of_the_ram_leaves_the_device_the_rest() {
        assert_eq!(Pool::new(40 * GIB, None, Some(4 * GIB)).device(), 36 * GIB);
        // It is a limit and no demand: the device keeps half.
        assert_eq!(Pool::new(40 * GIB, None, Some(64 * GIB)).device(), 20 * GIB);
    }
}
