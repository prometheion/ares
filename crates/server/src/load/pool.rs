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
//!   the pool, else a quarter. `--vram` names the device's part itself, and the host has the
//!   rest, at least an eighth of the pool.
//! - What the device leaves is the host's, also beyond its share: the engine page-locks at most
//!   the pool less what the plan gives the device ([`Pool::left`]). Before that the plan reckons
//!   with the size of the model's file.
//!
//! So a mixture whose experts fit the device's part has all of them in slots, and its tier in RAM
//! wants none ([`ares_model::mixture`]: a tier is planned with the experts that no slot holds).
//!
//! What other engines of the process booked of the pool is not subtracted from it: `bytes` comes
//! from what the machine has available now, which their memory has already lowered, so
//! subtracting what they booked would count their part twice.

use ares_core::units::Bytes;

/// The share of the pool kept for the host's side where `--ram` names none.
const HOST_SHARE: u64 = 4;

/// The least share of the pool that stays for the host's side whatever `--vram` names: a load
/// needs page-locked memory to run (the token table, the step buffers, the checkpoints).
const HOST_LEAST: u64 = 8;

/// What a cap named for the device leaves after what the process holds there already.
fn part_left(cap: u64, own: u64) -> u64 {
    cap.saturating_sub(own)
}

/// The memory a device and the host share, as a load found it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pool {
    /// What the engine may take of it, on the device and page-locked together.
    pub(crate) bytes: u64,
    /// What of it is kept for the host's side.
    pub(crate) host: u64,
}

impl Pool {
    /// The pool of `device`; `None` where its memory is its own. `ram` is `--ram`, `vram` the
    /// cap `--vram` sets for the device.
    pub(crate) fn of(
        device: &ares_vulkan::Device,
        ram: Option<u64>,
        vram: Option<u64>,
    ) -> Option<Self> {
        if !device.unified_memory() {
            return None;
        }
        let free = device.mem_info().ok()?.free;
        let machine = super::ram::machine();
        let available = machine.available().map(|a| a.saturating_sub(machine.headroom()));
        let vram = vram.map(|cap| part_left(cap, ares_gpu::own_vram(device).bytes));
        Some(Self::new(free, available, ram, vram))
    }

    /// The pool where the driver allows `free` and the machine has `available` less its headroom,
    /// where it says; `ram` is `--ram`, `vram` what `--vram` still leaves on the device.
    fn new(free: u64, available: Option<u64>, ram: Option<u64>, vram: Option<u64>) -> Self {
        let bytes = available.map_or(free, |available| free.min(available));
        let host = match vram {
            // What the operator gives the device is its part, and the host has the rest.
            Some(vram) => (bytes - vram.min(bytes)).max(bytes / HOST_LEAST),
            None => ram.map_or(bytes / HOST_SHARE, |ram| ram.min(bytes / 2)),
        };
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
        let pool = Pool::new(52 * GIB, Some(56 * GIB), None, None);
        assert_eq!((pool.bytes, pool.host, pool.device()), (52 * GIB, 13 * GIB, 39 * GIB));
        // A model of 20 GiB there leaves the host more than its share, and both together are the
        // pool.
        assert_eq!(pool.left(20 * GIB), 32 * GIB);
        assert_eq!(pool.left(pool.device()), pool.host);
        // A machine whose headroom is the tighter bound, and one that says nothing.
        assert_eq!(Pool::new(14 * GIB, Some(12 * GIB), None, None).bytes, 12 * GIB);
        assert_eq!(Pool::new(14 * GIB, None, None, None).bytes, 14 * GIB);
    }

    #[test]
    fn a_named_limit_of_the_ram_leaves_the_device_the_rest() {
        assert_eq!(Pool::new(40 * GIB, None, Some(4 * GIB), None).device(), 36 * GIB);
        // It is a limit and no demand: the device keeps half.
        assert_eq!(Pool::new(40 * GIB, None, Some(64 * GIB), None).device(), 20 * GIB);
    }

    #[test]
    fn a_named_part_of_the_device_leaves_the_host_the_rest() {
        let named = |vram| Pool::new(52 * GIB, None, None, Some(vram));
        let fifty = named(50 * GIB);
        assert_eq!((fifty.device(), fifty.host), (45 * GIB + GIB / 2, 6 * GIB + GIB / 2));
        let ten = named(10 * GIB);
        assert_eq!((ten.device(), ten.host), (10 * GIB, 42 * GIB));
        // A part larger than the pool leaves the host its eighth.
        let whole = named(100 * GIB);
        assert_eq!((whole.device(), whole.host), (45 * GIB + GIB / 2, 6 * GIB + GIB / 2));
        // --vram names the device's part, so --ram has the rest.
        let ram = Pool::new(52 * GIB, None, Some(4 * GIB), Some(10 * GIB));
        assert_eq!(ram.device(), 10 * GIB);
    }

    #[test]
    fn a_named_part_is_what_the_cap_leaves_after_what_the_process_holds() {
        let pool = Pool::new(24 * GIB, None, None, Some(part_left(30 * GIB, 28 * GIB)));
        assert_eq!((pool.device(), pool.host), (2 * GIB, 22 * GIB));
    }
}
