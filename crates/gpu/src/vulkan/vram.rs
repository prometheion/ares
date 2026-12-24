//! What the engine leaves of a Vulkan device's memory (`--vram`), and what the process holds
//! there: the counterpart of `ares_cuda::vram`, whose limits and arithmetic it takes.
//!
//! The limits are kept apart from CUDA's: the Vulkan loader numbers the devices its own way,
//! and a process may use both backends (the self-check does).
//!
//! **What the process holds** ([`own_vram`]) is the largest of the counts there are:
//!
//! - **The driver's or the kernel's count of the process**, which is what an operator sees from
//!   outside: NVML's on an NVIDIA card (`nvidia-smi`), the DRM file's `drm-total-<region>` of
//!   the video memory on the kernel drivers that report it (`amdgpu`, `xe`, `i915`).
//! - **`VK_EXT_memory_budget`'s usage**, which the specification calls an estimate of the
//!   process's use of a heap and leaves to the driver: RADV counts every buffer it makes, its
//!   own included; ANV counts the memory an application allocates; NVIDIA's leaves out its own
//!   (the context, the kernels' code). It serves alone where neither of the first is there.
//! - **What this process allocated** through `ares-vulkan`, on a driver without the extension.
//!
//! The largest, because a count can miss the process (NVML in a container of its own process
//! numbers reports none of it) and none of them counts what the process does not hold.

use std::sync::Mutex;

use ares_cuda::vram::VramLimit;

/// The limits of the Vulkan devices, by the loader's number.
static LIMITS: Mutex<Vec<(u32, VramLimit)>> = Mutex::new(Vec::new());

/// Sets what the engine leaves on Vulkan device `ordinal` (`None`: nothing).
pub fn set_vulkan_vram_limit(ordinal: u32, limit: Option<VramLimit>) {
    let mut limits = LIMITS.lock().unwrap_or_else(|e| e.into_inner());
    limits.retain(|(known, _)| *known != ordinal);
    if let Some(limit) = limit {
        limits.push((ordinal, limit));
    }
}

/// What the engine leaves on Vulkan device `ordinal`.
pub fn vulkan_vram_limit(ordinal: u32) -> Option<VramLimit> {
    let limits = LIMITS.lock().unwrap_or_else(|e| e.into_inner());
    limits.iter().find(|(known, _)| *known == ordinal).map(|(_, limit)| *limit)
}

/// Whose count says what the process holds on a Vulkan device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramCount {
    /// The NVIDIA driver's count of the process (NVML), all of it: what `nvidia-smi` shows.
    Nvml,
    /// The kernel driver's count of the process's buffers (DRM fdinfo).
    Kernel,
    /// The Vulkan driver's own count of the process (`VK_EXT_memory_budget`).
    Budget,
    /// What the engine allocated: the driver counts nothing.
    Buffers,
}

impl VramCount {
    /// Whose count it is and what it covers, for the log.
    pub fn covers(self) -> &'static str {
        match self {
            VramCount::Nvml => "by NVML, the driver's own memory included",
            VramCount::Kernel => "by the kernel driver's count of the process's buffers",
            VramCount::Budget => {
                "by the Vulkan driver's count of the process (VK_EXT_memory_budget), which may \
                 leave out the driver's own memory"
            }
            VramCount::Buffers => {
                "by what the engine allocated: the driver counts nothing, and its own memory is \
                 left out"
            }
        }
    }
}

/// What the process holds on a Vulkan device, and whose count that is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnVram {
    pub bytes: u64,
    pub count: VramCount,
}

/// What this process holds in the video memory of `device` now.
pub fn own_vram(device: &ares_vulkan::Device) -> OwnVram {
    let info = device.info();
    let nvml = || {
        let pci = info.pci.filter(|_| info.vendor_id == 0x10de)?;
        let (domain, bus, device) = (pci.domain, pci.bus, pci.device);
        let seen = ares_cuda::device_use(ares_cuda::PciAddress { domain, bus, device }).ok()?;
        Some((seen.own, VramCount::Nvml))
    };
    let kernel = || Some((device.kernel_memory()?.video_memory()?, VramCount::Kernel));
    largest(nvml().or_else(kernel), device.own_usage(), device.allocated())
}

/// The largest of what is counted from outside, by the driver's budget and by the engine.
fn largest(outside: Option<(u64, VramCount)>, budget: Option<u64>, allocated: u64) -> OwnVram {
    let counts = [
        Some((allocated, VramCount::Buffers)),
        budget.map(|bytes| (bytes, VramCount::Budget)),
        outside,
    ];
    let (bytes, count) = (counts.into_iter().flatten())
        .max_by_key(|(bytes, _)| *bytes)
        .unwrap_or((0, VramCount::Buffers));
    OwnVram { bytes, count }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn what_the_process_holds_is_the_largest_count_there_is() {
        let held = |outside, budget, allocated| {
            let own = largest(outside, budget, allocated);
            (own.bytes / MIB, own.count)
        };
        // NVIDIA: the driver's own memory is in NVML's count alone.
        let nvml = Some((900 * MIB, VramCount::Nvml));
        assert_eq!(held(nvml, Some(700 * MIB), 700 * MIB), (900, VramCount::Nvml));
        // The same where NVML does not see the process.
        let unseen = Some((0, VramCount::Nvml));
        assert_eq!(held(unseen, Some(720 * MIB), 700 * MIB), (720, VramCount::Budget));
        // Counts that agree: the one from outside is what the operator reads.
        let kernel = Some((700 * MIB, VramCount::Kernel));
        assert_eq!(held(kernel, Some(700 * MIB), 700 * MIB), (700, VramCount::Kernel));
        // A driver without a count of its own.
        assert_eq!(held(None, None, 700 * MIB), (700, VramCount::Buffers));
        assert_eq!(held(None, Some(0), 0), (0, VramCount::Budget));
    }

    #[test]
    fn the_limits_of_vulkan_devices_are_not_cudas() {
        // Numbers no other test uses.
        set_vulkan_vram_limit(910, Some(VramLimit::Cap(5 * MIB)));
        assert_eq!(vulkan_vram_limit(910), Some(VramLimit::Cap(5 * MIB)));
        assert_eq!(ares_cuda::vram::vram_limit(910), None);
        set_vulkan_vram_limit(910, None);
        assert_eq!(vulkan_vram_limit(910), None);
    }
}
