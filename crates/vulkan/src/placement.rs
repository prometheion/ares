//! Where device memory lives: the memory type and heap a large buffer was given, what the
//! driver's budget says per heap, and what the kernel says is resident where.
//!
//! Choosing a device-local memory type does not by itself put a buffer in video memory. RADV
//! (Mesa's AMD driver) asks the kernel for every allocation of its video-memory type as "video
//! memory or system memory" (its GTT spill, on by default), and amdgpu places a new buffer that
//! does not fit in the video memory free at that instant in system memory, whole and without
//! evicting anything; a buffer of the process's own address space (RADV's plain allocations)
//! that lies in one of its preferred places is never moved back. Memory freed a moment earlier
//! is not free yet either: amdgpu frees it from a worker once the unmapping of its addresses has
//! run. Nothing a Vulkan application reads tells: the budget counts the buffer in the device's
//! heap. (Read from Mesa's `radv_physical_device.c`, `radv_device_memory.c` and
//! `winsys/amdgpu/radv_amdgpu_bo.c`, and Linux's `amdgpu_object.c`, `amdgpu_gem.c`,
//! `amdgpu_vm.c` and `ttm_bo.c`, 2026-12-02; issue #134, where the 27B's weights of 9.8 GiB
//! were read over PCIe on an RX 9070 XT.)
//!
//! So a large allocation of fresh device memory ([`LARGE_ALLOCATION`] or more):
//! - waits, when the budget shows less free in the heap than it needs, for memory the driver is
//!   still giving back ([`wait_for_free`]), and goes ahead when none comes back for a while;
//! - is described, with what the kernel counts of this process on the device before and after
//!   it where Linux reports that (`/proc/self/fdinfo` of the driver's DRM file, the
//!   `drm-total-<region>` and `drm-resident-<region>` keys of `drm-usage-stats`; amdgpu before
//!   it printed those, Linux 6.8 for one, prints the same counts as `amd-requested-<region>` and
//!   `drm-memory-<region>`): what was allocated for one region and lives in another shows there,
//!   whichever driver it is;
//! - is freed and made once more when the kernel placed most of it elsewhere, after waiting until
//!   no more memory comes back ([`Watch::retry`]): memory still on its way back then has
//!   arrived. Where the device has too little room in truth (RADV's budget can show up to
//!   256 MiB more than there is, as it rounds the size of video memory up), the second one lands
//!   elsewhere too, and is kept and reported;
//! - is handed to the observer of [`on_large_allocation`], where the server logs it.
//!
//! On a device with unified memory (an integrated GPU, `Device::unified_memory`) the heap is
//! system memory: the allocation neither waits nor is made twice, and nothing of it is counted
//! as displaced (`displaced` is `None`), since the kernel's resident count there is only what
//! was touched yet (#207: every allocation of 32 MiB or more on the Arrow Lake iGPU waited
//! 500 ms, was made twice and was warned about).

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ash::vk;

use crate::device::Device;

/// The size from which an allocation of fresh device memory is watched: the weights, K and V,
/// the step's scratch and the larger buffers of a model, not the small ones.
pub const LARGE_ALLOCATION: u64 = 32 << 20;

/// One large allocation of fresh device memory, as it was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LargeAllocation {
    /// The device's ordinal.
    pub device: u32,
    /// The bytes of the allocation (what the buffer requires, at least what was asked for).
    pub bytes: u64,
    /// The memory type, its flags in Vulkan's words, and its heap.
    pub memory_type: u32,
    pub type_flags: String,
    pub heap: u32,
    pub heap_bytes: u64,
    pub heap_flags: String,
    /// What the driver's budget left free in the heap before the allocation, and after the wait
    /// for memory the driver was still giving back (`None` without `VK_EXT_memory_budget`).
    pub free_before: Option<u64>,
    pub free_at_allocation: Option<u64>,
    /// How long the allocation waited for that memory.
    pub waited: Duration,
    /// How many of its bytes the kernel placed outside the region it was allocated for, by its
    /// count of this process before and after (`None` where the kernel does not count).
    pub displaced: Option<u64>,
    /// Whether it was made a second time because the kernel had placed most of the first one
    /// elsewhere (`displaced` and the free bytes are then the second one's).
    pub retried: bool,
}

type Observer = Box<dyn Fn(&LargeAllocation) + Send + Sync>;

static OBSERVER: OnceLock<Observer> = OnceLock::new();

/// Calls `observer` after every large allocation of fresh device memory, on the thread that made
/// it. The first observer set stays.
pub fn on_large_allocation(observer: impl Fn(&LargeAllocation) + Send + Sync + 'static) {
    let _ = OBSERVER.set(Box::new(observer));
}

/// The flags of a memory type in Vulkan's words, `DEVICE_LOCAL|HOST_VISIBLE`, or `none`.
pub(crate) fn type_flags(flags: vk::MemoryPropertyFlags) -> String {
    use vk::MemoryPropertyFlags as F;
    let names = [
        (F::DEVICE_LOCAL, "DEVICE_LOCAL"),
        (F::HOST_VISIBLE, "HOST_VISIBLE"),
        (F::HOST_COHERENT, "HOST_COHERENT"),
        (F::HOST_CACHED, "HOST_CACHED"),
        (F::LAZILY_ALLOCATED, "LAZILY_ALLOCATED"),
        (F::PROTECTED, "PROTECTED"),
        (F::DEVICE_COHERENT_AMD, "DEVICE_COHERENT_AMD"),
        (F::DEVICE_UNCACHED_AMD, "DEVICE_UNCACHED_AMD"),
        (F::RDMA_CAPABLE_NV, "RDMA_CAPABLE_NV"),
    ];
    join_flags(names.iter().filter(|(flag, _)| flags.contains(*flag)).map(|(_, name)| *name))
}

/// The flags of a memory heap in Vulkan's words, or `none` (system memory).
pub(crate) fn heap_flags(flags: vk::MemoryHeapFlags) -> String {
    use vk::MemoryHeapFlags as F;
    let names = [(F::DEVICE_LOCAL, "DEVICE_LOCAL"), (F::MULTI_INSTANCE, "MULTI_INSTANCE")];
    join_flags(names.iter().filter(|(flag, _)| flags.contains(*flag)).map(|(_, name)| *name))
}

fn join_flags<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let joined = names.collect::<Vec<_>>().join("|");
    if joined.is_empty() { "none".to_owned() } else { joined }
}

/// How long a large allocation waits for memory the driver is still giving back: it reads the
/// budget every `poll`, and goes ahead once the heap has room, once nothing came back for
/// `stall`, or after `limit` in all.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Patience {
    pub poll: Duration,
    pub stall: Duration,
    pub limit: Duration,
}

/// The patience of an allocation. amdgpu gives a freed buffer back within milliseconds of its
/// unmapping; half a second without any memory coming back means none is on its way.
pub(crate) const PATIENCE: Patience = Patience {
    poll: Duration::from_millis(2),
    stall: Duration::from_millis(500),
    limit: Duration::from_secs(5),
};

/// What [`wait_for_free`] found: the free bytes at the start and at the end, and how long it
/// waited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Waited {
    pub first: u64,
    pub last: u64,
    pub waited: Duration,
}

/// Waits until `free()` is at least `needed`, by `patience`: `sleep` sleeps and `now` is the
/// time since an arbitrary start (both given, so that a test runs the wait on a clock of its
/// own).
pub(crate) fn wait_for_free(
    needed: u64,
    patience: Patience,
    mut free: impl FnMut() -> u64,
    mut sleep: impl FnMut(Duration),
    mut now: impl FnMut() -> Duration,
) -> Waited {
    let start = now();
    let first = free();
    let (mut last, mut best, mut grew) = (first, first, start);
    while last < needed {
        let elapsed = now() - start;
        if elapsed >= patience.limit || now() - grew >= patience.stall {
            break;
        }
        sleep(patience.poll);
        last = free();
        if last > best {
            best = last;
            grew = now();
        }
    }
    Waited { first, last, waited: now() - start }
}

/// What the kernel counts of a process's memory in one region of a device (DRM fdinfo): what
/// was allocated for the region (`drm-total-<region>`, or amdgpu's older
/// `amd-requested-<region>`; amdgpu files a buffer that may live in video or system memory
/// under video memory) and what lives there now (`drm-resident-<region>`, or the older
/// `drm-memory-<region>`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Region {
    /// The kernel driver's name of the region: `vram`, `gtt` and `cpu` on amdgpu.
    pub name: String,
    pub total: Option<u64>,
    pub resident: Option<u64>,
}

/// What the kernel counts of this process's memory on one device, per region, over every DRM
/// file of the process on that device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelMemory {
    /// The kernel driver (`drm-driver`): `amdgpu`, `xe`, `i915`.
    pub driver: String,
    pub regions: Vec<Region>,
}

impl KernelMemory {
    /// What the kernel counts the process to hold in the device's video memory: allocated for
    /// it or living there, whichever is more, of the regions that are video memory (`vram` on
    /// amdgpu, `vram0` and on on xe, `local0` and on on i915). `None` where it names none (an
    /// integrated GPU of Intel's).
    pub fn video_memory(&self) -> Option<u64> {
        let of = |r: &Region| r.total.max(r.resident);
        let video = |r: &&Region| r.name.starts_with("vram") || r.name.starts_with("local");
        self.regions.iter().filter(video).filter_map(of).reduce(|a, b| a + b)
    }

    /// The bytes that live outside the region they were allocated for: per region, what was
    /// allocated for it less what lives there, where that is more. `None` where no region has
    /// both counts. Intel's regions of system memory (`system0` of i915 and xe) are left out:
    /// what is not resident there is not elsewhere but not touched yet (on the Arrow Lake iGPU,
    /// whose only memory is system memory, 72 MiB of 110 MiB were "displaced" so, #207).
    pub fn displaced(&self) -> Option<u64> {
        let both: Vec<(u64, u64)> = self
            .regions
            .iter()
            .filter(|r| !r.name.starts_with("system"))
            .filter_map(|r| Some((r.total?, r.resident?)))
            .collect();
        (!both.is_empty())
            .then(|| both.iter().map(|(total, resident)| total.saturating_sub(*resident)).sum())
    }

    /// The region named `name`.
    pub fn region(&self, name: &str) -> Option<&Region> {
        self.regions.iter().find(|r| r.name == name)
    }

    /// Adds the counts of `other`, a further DRM file of the same device.
    fn add(&mut self, other: KernelMemory) {
        if self.driver.is_empty() {
            self.driver = other.driver;
        }
        for region in other.regions {
            match self.regions.iter_mut().find(|r| r.name == region.name) {
                Some(mine) => {
                    mine.total = sum(mine.total, region.total);
                    mine.resident = sum(mine.resident, region.resident);
                }
                None => self.regions.push(region),
            }
        }
    }
}

fn sum(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a + b),
        (a, b) => a.or(b),
    }
}

/// One DRM file of the process, as its fdinfo describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Client {
    /// `drm-pdev`: the PCI address, `0000:03:00.0`.
    pub pdev: String,
    /// `drm-client-id`: files that were duplicated share it.
    pub id: String,
    pub memory: KernelMemory,
}

/// A size of fdinfo: a number with an optional unit, `4942 KiB`.
fn parse_size(value: &str) -> Option<u64> {
    let mut words = value.split_whitespace();
    let number: u64 = words.next()?.parse().ok()?;
    let scale = match words.next() {
        None => 1,
        Some("KiB") => 1 << 10,
        Some("MiB") => 1 << 20,
        Some("GiB") => 1 << 30,
        Some(_) => return None,
    };
    number.checked_mul(scale)
}

/// The region named `name` of `regions`, added when it is not there.
fn region<'r>(regions: &'r mut Vec<Region>, name: &str) -> &'r mut Region {
    match regions.iter().position(|r| r.name == name) {
        Some(at) => &mut regions[at],
        None => {
            regions.push(Region { name: name.to_owned(), ..Region::default() });
            regions.last_mut().expect("pushed just above")
        }
    }
}

/// Reads the fdinfo of a DRM file (`drm-usage-stats`); `None` for any other file.
pub(crate) fn parse_fdinfo(text: &str) -> Option<Client> {
    let (mut pdev, mut id, mut driver) = (None, None, String::new());
    let mut regions: Vec<Region> = Vec::new();
    // The older amdgpu keys of what is resident and what was allocated, used where
    // `drm-resident-` and `drm-total-` are missing. amdgpu printed them before the generic keys
    // (Linux 6.8 prints only these): `amd-requested-<region>` counts every buffer under the
    // first of video memory and GTT it prefers, as `drm-total-` does later.
    let mut legacy: Vec<(String, u64)> = Vec::new();
    let mut requested: Vec<(String, u64)> = Vec::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else { continue };
        let (key, value) = (key.trim(), value.trim());
        match key {
            "drm-pdev" => pdev = Some(value.to_owned()),
            "drm-client-id" => id = Some(value.to_owned()),
            "drm-driver" => driver = value.to_owned(),
            _ => {
                if let Some(name) = key.strip_prefix("drm-total-") {
                    region(&mut regions, name).total = parse_size(value);
                } else if let Some(name) = key.strip_prefix("drm-resident-") {
                    region(&mut regions, name).resident = parse_size(value);
                } else if let Some(name) = key.strip_prefix("drm-memory-")
                    && let Some(bytes) = parse_size(value)
                {
                    legacy.push((name.to_owned(), bytes));
                } else if let Some(name) = key.strip_prefix("amd-requested-")
                    && let Some(bytes) = parse_size(value)
                {
                    requested.push((name.to_owned(), bytes));
                }
            }
        }
    }
    for (name, bytes) in legacy {
        region(&mut regions, &name).resident.get_or_insert(bytes);
    }
    // Only for a region the kernel says what lives in (not `amd-requested-visible-vram`).
    for (name, bytes) in requested {
        if let Some(r) = regions.iter_mut().find(|r| r.name == name && r.resident.is_some()) {
            r.total.get_or_insert(bytes);
        }
    }
    Some(Client { pdev: pdev?, id: id?, memory: KernelMemory { driver, regions } })
}

/// What the kernel counts of this process's memory on the device at PCI address `pci`, over the
/// process's DRM files of that device. `None` where no such file reports memory (another
/// system than Linux, a kernel driver without these counts, a device the process reaches
/// otherwise).
pub(crate) fn kernel_memory(pci: &str) -> Option<KernelMemory> {
    #[cfg(target_os = "linux")]
    {
        let mut seen: Vec<String> = Vec::new();
        let mut all = KernelMemory::default();
        for entry in std::fs::read_dir("/proc/self/fd").ok()?.flatten() {
            let Ok(target) = std::fs::read_link(entry.path()) else { continue };
            if !target.starts_with("/dev/dri/") {
                continue;
            }
            let fdinfo = format!("/proc/self/fdinfo/{}", entry.file_name().to_string_lossy());
            let Ok(text) = std::fs::read_to_string(fdinfo) else { continue };
            let Some(client) = parse_fdinfo(&text) else { continue };
            if client.pdev != pci || seen.contains(&client.id) {
                continue;
            }
            seen.push(client.id);
            all.add(client.memory);
        }
        (!all.regions.is_empty()).then_some(all)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pci;
        None
    }
}

/// One memory heap of a device and what the driver's budget says of it now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapUse {
    pub index: u32,
    pub bytes: u64,
    /// Its flags in Vulkan's words (`DEVICE_LOCAL`, or `none` for system memory).
    pub flags: String,
    pub device_local: bool,
    /// The budget of the process in the heap and what the driver counts the process to hold
    /// there (`VK_EXT_memory_budget`; `None` without it). How a driver counts is its own: RADV
    /// counts a buffer in the heap of the type it was allocated as, wherever the kernel put it.
    pub budget: Option<u64>,
    pub usage: Option<u64>,
}

/// One memory type of a device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryTypeInfo {
    pub index: u32,
    pub flags: String,
    pub heap: u32,
}

/// The memory of a device as its driver describes it, and the types this crate takes there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryLayout {
    pub heaps: Vec<HeapUse>,
    pub types: Vec<MemoryTypeInfo>,
    /// The type of a buffer of device memory ([`crate::DeviceBuffer::new`]) and of a staging
    /// buffer ([`crate::StagingBuffer`]), by the types the driver allows such a buffer.
    pub device_buffers: Option<u32>,
    pub staging: Option<u32>,
}

impl Device {
    /// The device's heaps with the driver's budget now, its memory types, and which of them this
    /// crate's buffers take.
    pub fn memory_layout(&self) -> MemoryLayout {
        let memory = &self.physical().memory;
        let budget = self.budget();
        let heaps = memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .enumerate()
            .map(|(index, heap)| HeapUse {
                index: index as u32,
                bytes: heap.size,
                flags: heap_flags(heap.flags),
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget: budget.as_ref().and_then(|(b, _)| b.get(index).copied()),
                usage: budget.as_ref().and_then(|(_, u)| u.get(index).copied()),
            })
            .collect();
        let types = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .map(|(index, ty)| MemoryTypeInfo {
                index: index as u32,
                flags: type_flags(ty.property_flags),
                heap: ty.heap_index,
            })
            .collect();
        let chosen = |usage: vk::BufferUsageFlags, rules| {
            let bits = self.memory_type_bits(usage)?;
            crate::memory::pick_memory_type(memory, bits, rules)
        };
        MemoryLayout {
            heaps,
            types,
            device_buffers: chosen(crate::instance::BUFFER_USAGE, crate::memory::DEVICE_RULES),
            staging: chosen(
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                crate::memory::HOST_RULES,
            ),
        }
    }

    /// The memory types the driver allows a small buffer of `usage`, read from one made and
    /// destroyed for the question.
    fn memory_type_bits(&self, usage: vk::BufferUsageFlags) -> Option<u32> {
        let raw = self.raw();
        let info = vk::BufferCreateInfo::default().size(4096).usage(usage);
        // SAFETY: the device is alive and `info` is a valid description.
        let buffer = unsafe { raw.create_buffer(&info, None) }.ok()?;
        // SAFETY: the buffer was created just above, and is destroyed once, unused.
        let bits = unsafe {
            let bits = raw.get_buffer_memory_requirements(buffer).memory_type_bits;
            raw.destroy_buffer(buffer, None);
            bits
        };
        Some(bits)
    }
}

/// The watch over one large allocation: made before it, finished after it.
pub(crate) struct Watch<'a> {
    device: &'a Device,
    /// One large allocation of a device at a time, so that the kernel's counts before and after
    /// are this one's.
    _turn: std::sync::MutexGuard<'a, ()>,
    memory_type: u32,
    bytes: u64,
    free_before: Option<u64>,
    free_at_allocation: Option<u64>,
    waited: Duration,
    kernel_before: Option<KernelMemory>,
    retried: bool,
}

impl<'a> Watch<'a> {
    /// Before `bytes` of memory type `memory_type` are allocated on `device`: notes what the
    /// kernel counts, and waits for room in the type's heap.
    pub(crate) fn begin(device: &'a Device, memory_type: u32, bytes: u64) -> Self {
        let turn = crate::device::lock(&device.0.large);
        let heap = device.physical().memory.memory_types[memory_type as usize].heap_index;
        // On unified memory the device's heap is system memory: nothing lives "elsewhere", the
        // kernel's count of what is resident is only what was touched yet, and no video memory
        // is on its way back. So such an allocation neither waits nor is made twice (#207).
        let unified = device.unified_memory();
        let kernel_before = if unified { None } else { device.kernel_memory() };
        let begun = Instant::now();
        let (free_before, free_at_allocation, waited) = match device.heap_free(heap) {
            None => (None, None, Duration::ZERO),
            Some(free) if unified => (Some(free), Some(free), Duration::ZERO),
            Some(_) => {
                let waited = wait_for_free(
                    bytes,
                    PATIENCE,
                    || device.heap_free(heap).unwrap_or(0),
                    std::thread::sleep,
                    || begun.elapsed(),
                );
                (Some(waited.first), Some(waited.last), waited.waited)
            }
        };
        Self {
            device,
            _turn: turn,
            memory_type,
            bytes,
            free_before,
            free_at_allocation,
            waited,
            kernel_before,
            retried: false,
        }
    }

    /// The bytes of the allocation made since [`Watch::begin`] (or [`Watch::retry`]) that the
    /// kernel counts outside their region; `None` where it does not count.
    fn displaced(&self) -> Option<u64> {
        let before = self.kernel_before.as_ref()?.displaced()?;
        let after = self.device.kernel_memory()?.displaced()?;
        Some(after.saturating_sub(before).min(self.bytes))
    }

    /// Whether the allocation just made should be freed and made once more: the kernel placed
    /// most of it outside the region it was allocated for, and it has not been made twice yet.
    pub(crate) fn should_retry(&self) -> bool {
        !self.retried && self.displaced().is_some_and(|bytes| bytes >= self.bytes / 2)
    }

    /// After the misplaced allocation was freed: waits until no more memory comes back to the
    /// heap (nothing for [`PATIENCE`]'s stall, at most its limit), and notes the kernel's count
    /// again for the second one.
    pub(crate) fn retry(&mut self) {
        let heap = self.device.physical().memory.memory_types[self.memory_type as usize].heap_index;
        let begun = Instant::now();
        if self.device.heap_free(heap).is_some() {
            let waited = wait_for_free(
                u64::MAX,
                PATIENCE,
                || self.device.heap_free(heap).unwrap_or(0),
                std::thread::sleep,
                || begun.elapsed(),
            );
            self.free_at_allocation = Some(waited.last);
            self.waited += waited.waited;
        }
        self.kernel_before = self.device.kernel_memory();
        self.retried = true;
    }

    /// After the allocation: describes it and hands it to the observer.
    pub(crate) fn finish(self) -> LargeAllocation {
        let memory = &self.device.physical().memory;
        let ty = memory.memory_types[self.memory_type as usize];
        let heap = memory.memory_heaps[ty.heap_index as usize];
        let displaced = self.displaced();
        let allocation = LargeAllocation {
            device: self.device.ordinal(),
            bytes: self.bytes,
            memory_type: self.memory_type,
            type_flags: type_flags(ty.property_flags),
            heap: ty.heap_index,
            heap_bytes: heap.size,
            heap_flags: heap_flags(heap.flags),
            free_before: self.free_before,
            free_at_allocation: self.free_at_allocation,
            waited: self.waited,
            displaced,
            retried: self.retried,
        };
        if let Some(observer) = OBSERVER.get() {
            observer(&allocation);
        }
        allocation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    /// A clock that moves only when the wait sleeps.
    fn run(needed: u64, mut free: impl FnMut(Duration) -> u64) -> Waited {
        let clock = std::cell::Cell::new(Duration::ZERO);
        wait_for_free(
            needed,
            PATIENCE,
            || free(clock.get()),
            |d| clock.set(clock.get() + d),
            || clock.get(),
        )
    }

    #[test]
    fn the_kernels_count_of_video_memory_is_its_regions_of_video_memory() {
        let of = |regions: &[(&str, Option<u64>, Option<u64>)]| {
            let regions = (regions.iter())
                .map(|&(name, total, resident)| Region { name: name.into(), total, resident })
                .collect();
            KernelMemory { driver: "amdgpu".into(), regions }.video_memory()
        };
        let gtt = ("gtt", Some(700), Some(900));
        // amdgpu: what was allocated for it, also where the kernel put some of it elsewhere.
        assert_eq!(of(&[("vram", Some(1000), Some(800)), gtt]), Some(1000));
        // An older amdgpu, which counts only what lives there.
        assert_eq!(of(&[gtt, ("vram", None, Some(800))]), Some(800));
        // xe and i915 number theirs.
        assert_eq!(of(&[("vram0", Some(300), Some(300)), ("vram1", Some(50), None)]), Some(350));
        assert_eq!(of(&[("system0", Some(9), Some(9)), ("local0", Some(40), Some(30))]), Some(40));
        // An integrated GPU has none.
        assert_eq!(of(&[("system0", Some(9), Some(9))]), None);
    }

    #[test]
    fn room_that_is_there_is_not_waited_for() {
        let waited = run(10 * GIB, |_| 14 * GIB);
        assert_eq!(waited, Waited { first: 14 * GIB, last: 14 * GIB, waited: Duration::ZERO });
    }

    #[test]
    fn memory_freed_a_moment_ago_is_waited_for() {
        // The probe's 9.8 GiB come back after 6 ms (amdgpu frees them from a worker).
        let waited =
            run(9800 * MIB, |t| if t < Duration::from_millis(6) { 5 * GIB } else { 15 * GIB });
        assert_eq!(waited.first, 5 * GIB);
        assert_eq!(waited.last, 15 * GIB);
        assert_eq!(waited.waited, Duration::from_millis(6));
    }

    #[test]
    fn memory_that_does_not_come_back_is_waited_for_until_it_stalls() {
        // Another program holds it: nothing changes, and the allocation goes ahead after the
        // stall.
        let waited = run(10 * GIB, |_| 4 * GIB);
        assert_eq!(waited.last, 4 * GIB);
        assert!(
            waited.waited >= PATIENCE.stall && waited.waited < PATIENCE.stall + 2 * PATIENCE.poll
        );
        // Memory that trickles back keeps the wait going, up to the limit.
        let waited = run(10 * GIB, |t| 4 * GIB + (t.as_millis() as u64) * MIB / 10);
        assert!(waited.last < 10 * GIB);
        assert!(
            waited.waited >= PATIENCE.limit && waited.waited < PATIENCE.limit + 2 * PATIENCE.poll
        );
    }

    #[test]
    fn before_a_second_try_the_wait_lasts_until_nothing_more_comes_back() {
        // `Watch::retry` waits for no amount: memory comes back for 20 ms, then nothing.
        let waited =
            run(u64::MAX, |t| 4 * GIB + t.min(Duration::from_millis(20)).as_millis() as u64 * MIB);
        assert_eq!(waited.last, 4 * GIB + 20 * MIB);
        let until = Duration::from_millis(20) + PATIENCE.stall;
        assert!(waited.waited >= until && waited.waited < until + 2 * PATIENCE.poll, "{waited:?}");
    }

    /// The fdinfo of the tester's `ares` on the RX 9070 XT as the kernel would print it
    /// (`amdgpu_show_fdinfo`), with the numbers `amdgpu_top` showed: the arena of the weights
    /// was allocated for video memory and lives in GTT.
    const AMDGPU_SPILLED: &str = "pos:\t0\nflags:\t02100002\nmnt_id:\t26\nino:\t1063\n\
        drm-driver:\tamdgpu\ndrm-client-id:\t1527\ndrm-pdev:\t0000:03:00.0\npasid:\t32771\n\
        drm-total-vram:\t15160832 KiB\ndrm-resident-vram:\t5060608 KiB\n\
        drm-purgeable-vram:\t0\ndrm-total-gtt:\t5120 KiB\ndrm-resident-gtt:\t10106880 KiB\n\
        drm-purgeable-gtt:\t0\ndrm-total-cpu:\t0\ndrm-resident-cpu:\t0\n\
        drm-memory-vram:\t5060608 KiB\ndrm-memory-gtt: \t10106880 KiB\ndrm-memory-cpu: \t0 KiB\n\
        amd-evicted-vram:\t0 KiB\namd-requested-vram:\t15160832 KiB\n\
        amd-requested-gtt:\t5120 KiB\ndrm-engine-gfx:\t81234567 ns\n";

    #[test]
    fn amdgpu_fdinfo_shows_video_memory_that_lives_in_gtt() {
        let client = parse_fdinfo(AMDGPU_SPILLED).expect("a DRM file");
        assert_eq!(client.pdev, "0000:03:00.0");
        assert_eq!(client.id, "1527");
        let memory = client.memory;
        assert_eq!(memory.driver, "amdgpu");
        let vram = memory.region("vram").expect("vram");
        assert_eq!(vram.total, Some(15160832 << 10));
        assert_eq!(vram.resident, Some(5060608 << 10));
        assert_eq!(memory.region("gtt").expect("gtt").resident, Some(10106880 << 10));
        // 9,870 MiB placed for video memory live elsewhere; GTT holding more than was
        // allocated for it counts nothing.
        assert_eq!(memory.displaced(), Some((15160832 - 5060608) << 10));
    }

    /// The same process as Linux 6.8 (Ubuntu 24.04's kernel) prints it
    /// (`amdgpu_show_fdinfo`, `amdgpu_bo_get_memory` of v6.8): no `drm-total-` or
    /// `drm-resident-`, but `amd-requested-<region>` by the buffers' preferred places, and an
    /// `amd-evicted-vram` that does count video memory placed in GTT.
    const AMDGPU_6_8_SPILLED: &str = "pos:\t0\nflags:\t02100002\nmnt_id:\t26\nino:\t1063\n\
        drm-driver:\tamdgpu\ndrm-client-id:\t1527\ndrm-pdev:\t0000:03:00.0\npasid:\t32771\n\
        drm-memory-vram:\t5060608 KiB\ndrm-memory-gtt: \t10106880 KiB\ndrm-memory-cpu: \t0 KiB\n\
        amd-memory-visible-vram:\t5060608 KiB\namd-evicted-vram:\t10100224 KiB\n\
        amd-evicted-visible-vram:\t0 KiB\namd-requested-vram:\t15160832 KiB\n\
        amd-requested-visible-vram:\t0 KiB\namd-requested-gtt:\t5120 KiB\n\
        drm-engine-gfx:\t81234567 ns\n";

    #[test]
    fn an_older_amdgpu_shows_the_spill_by_its_own_keys() {
        let memory = parse_fdinfo(AMDGPU_6_8_SPILLED).expect("a DRM file").memory;
        let vram = memory.region("vram").expect("vram");
        assert_eq!(vram.total, Some(15160832 << 10));
        assert_eq!(vram.resident, Some(5060608 << 10));
        assert_eq!(memory.region("gtt").expect("gtt").total, Some(5120 << 10));
        assert_eq!(memory.displaced(), Some((15160832 - 5060608) << 10));
        // The visible window is no region of its own.
        assert_eq!(memory.region("visible-vram"), None);
        // The generic key wins where both are printed (7.4 prints both, alike).
        let both = parse_fdinfo(AMDGPU_SPILLED).expect("a DRM file").memory;
        assert_eq!(both.displaced(), memory.displaced());
    }

    #[test]
    fn fdinfo_without_totals_or_of_other_files_tells_nothing() {
        // A driver that says what lives where, but not what was allocated for it.
        let old = "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\n\
                   drm-memory-vram:\t1024 KiB\ndrm-memory-gtt: \t2048 KiB\n";
        let memory = parse_fdinfo(old).expect("a DRM file").memory;
        assert_eq!(memory.region("gtt").expect("gtt").resident, Some(2 << 20));
        assert_eq!(memory.displaced(), None);
        // A DRM file without memory counts (NVIDIA's nvidia-drm), and a file that is not one.
        let bare = "drm-driver:\tnvidia-drm\ndrm-pdev:\t0000:01:00.0\ndrm-client-id:\t3\n";
        assert_eq!(parse_fdinfo(bare).expect("a DRM file").memory.regions, Vec::new());
        assert_eq!(parse_fdinfo("pos:\t0\nflags:\t02\n"), None);
    }

    #[test]
    fn other_drivers_regions_are_read_by_the_same_keys() {
        // Intel's xe names its regions `system0` and `vram0`, with sizes in plain bytes.
        let xe = "drm-driver:\txe\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t11\n\
                  drm-total-system0:\t4096\ndrm-resident-system0:\t4096\n\
                  drm-total-vram0:\t8 MiB\ndrm-resident-vram0:\t8 MiB\n";
        let memory = parse_fdinfo(xe).expect("a DRM file").memory;
        assert_eq!(memory.region("vram0").expect("vram0").total, Some(8 << 20));
        assert_eq!(memory.displaced(), Some(0));
        // Two files of one device add up.
        let mut both = memory.clone();
        both.add(memory);
        assert_eq!(both.region("vram0").expect("vram0").resident, Some(16 << 20));
        assert_eq!(parse_size("12 TiB"), None);
        // i915 on an iGPU: system memory not resident yet is not displaced (#207).
        let i915 = "drm-driver:\ti915\ndrm-pdev:\t0000:00:02.0\ndrm-client-id:\t5\n\
                    drm-total-system0:\t112184 KiB\ndrm-resident-system0:\t41268 KiB\n\
                    drm-total-stolen-local0:\t0\ndrm-resident-stolen-local0:\t0\n";
        let memory = parse_fdinfo(i915).expect("a DRM file").memory;
        assert_eq!(memory.region("system0").expect("system0").total, Some(112184 << 10));
        assert_eq!(memory.displaced(), Some(0));
    }

    #[test]
    fn flags_are_named_in_vulkans_words() {
        use vk::MemoryPropertyFlags as F;
        assert_eq!(type_flags(F::DEVICE_LOCAL), "DEVICE_LOCAL");
        assert_eq!(
            type_flags(F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED),
            "HOST_VISIBLE|HOST_COHERENT|HOST_CACHED"
        );
        assert_eq!(heap_flags(vk::MemoryHeapFlags::empty()), "none");
    }
}
