//! On Vulkan, the engine's page-locked host memory is memory of the heap a device reads over the
//! bus (`ares_vulkan::Device::host_heap`): the driver's memory the host maps where one device
//! uses it, host pages each device imports where several do. On amdgpu that heap is the GTT,
//! half the machine's RAM by default, and every submission must be able to make all of it
//! resident: a plan that locks more than the heap holds loses the device at the first
//! submission past it (#346, a 33.4 GiB tier of experts in a 31.35 GiB heap). So on Vulkan
//! everything `--ram` covers that is page-locked (the tier of experts, K and V in RAM, the prompt
//! cache's locked part, the step buffers) is capped by what the heap allows: the driver's budget
//! for it (`VK_EXT_memory_budget`, which other programs' use lowers) or else its size, less what
//! this process already holds there, less a headroom. CUDA locks host memory without such a
//! heap: no cap there.

use ares_core::units::Bytes;
use ares_vulkan::HeapState;

use super::Held;
use super::devices::Opened;

/// The share of the heap kept free beside the engine's page-locked memory (a quarter): the
/// driver's own use of it (command buffers, descriptors, what it moves out of a full VRAM) and on
/// amdgpu TTM's limit of pages, which by default equals the GTT's size, so that a heap filled to
/// its size makes the kernel swap the device's memory out under every submission.
pub(crate) const HEADROOM_SHARE: u64 = 4;

/// What the host-visible heap of the devices of a load allows the engine to page-lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapCap {
    /// The device whose heap allows the least, and that heap.
    pub(crate) ordinal: u32,
    pub(crate) heap: HeapState,
    /// What the engine may page-lock under it.
    pub(crate) cap: u64,
}

impl HeapCap {
    /// The cap that `heap` of device `ordinal` sets: what the driver allows the process in it
    /// (its budget, never above its size), less what the process already holds there, less
    /// [`HEADROOM_SHARE`] of its size.
    pub(crate) fn of(ordinal: u32, heap: HeapState) -> Self {
        let allows = heap.budget.unwrap_or(heap.size).min(heap.size);
        let cap = allows
            .saturating_sub(heap.usage.unwrap_or(0))
            .saturating_sub(heap.size / HEADROOM_SHARE);
        Self { ordinal, heap, cap }
    }

    /// The smallest cap of the `heaps` of the devices of a load (ordinal and heap); `None`
    /// without any (CUDA).
    pub(crate) fn least(heaps: impl IntoIterator<Item = (u32, HeapState)>) -> Option<Self> {
        heaps.into_iter().map(|(ordinal, heap)| Self::of(ordinal, heap)).min_by_key(|c| c.cap)
    }

    /// The cap of the Vulkan devices of `held`; `None` on CUDA.
    pub(crate) fn of_held(held: &[Held]) -> Option<Self> {
        Self::least(held.iter().filter_map(|h| match &h.device {
            Opened::Vulkan(device, info) => Some((info.ordinal, device.host_heap()?)),
            Opened::Cuda(_) => None,
        }))
    }

    /// `limit`, the bytes the engine would page-lock, cut to the cap.
    pub(crate) fn cut(cap: Option<&Self>, limit: u64) -> u64 {
        cap.map_or(limit, |c| limit.min(c.cap))
    }

    /// Why the cap is what it is, for the log and a refusal.
    pub(crate) fn why(&self) -> String {
        let h = &self.heap;
        format!(
            "on Vulkan page-locked memory is memory of the heap device {} reads over the bus \
             (heap {}, {}{}{}), which every submission must be able to make resident: the \
             engine page-locks at most {}, the heap less {} kept free{}",
            self.ordinal,
            h.index,
            Bytes(h.size),
            h.budget.map_or(String::new(), |b| format!(", the driver's budget {}", Bytes(b))),
            match h.usage {
                Some(held) if held > 0 => format!(", of which this process holds {}", Bytes(held)),
                _ => String::new(),
            },
            Bytes(self.cap),
            Bytes(h.size / HEADROOM_SHARE),
            if h.budget.is_some_and(|b| b < h.size) { " and what other programs hold" } else { "" },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// The tester's RX 9070 XT on a machine of 64 GB (#346): heap 0, the GTT, 31.35 GiB.
    fn gtt(budget: Option<u64>, usage: Option<u64>) -> HeapState {
        HeapState {
            index: 0,
            size: (31.35 * GIB as f64) as u64,
            budget,
            usage,
            device_local: false,
        }
    }

    #[test]
    fn the_testers_tier_of_33_gib_is_cut_under_the_heap_of_31_gib() {
        // No --ram: the plan took what the machine had, and the tier alone came to 33.39 GiB.
        let tier = (33.39 * GIB as f64) as u64;
        let size = gtt(None, None).size;
        let cap = HeapCap::least([(0, gtt(Some(size), Some(40 << 20)))]).unwrap();
        let cut = HeapCap::cut(Some(&cap), 60 * GIB);
        assert!(cut < tier && cut < size, "{}", Bytes(cut));
        // A quarter of the heap stays free, and what the process holds there already.
        assert_eq!(cut, size - (40 << 20) - size / 4);
        assert_eq!(Bytes(cut).to_string(), "23.47 GiB");
        // The tester's workaround, --ram 26G, is cut as well.
        assert_eq!(HeapCap::cut(Some(&cap), 26 * GIB), cut);
        // A limit under the cap stays.
        assert_eq!(HeapCap::cut(Some(&cap), 16 * GIB), 16 * GIB);
        // CUDA: no heap, no cap.
        assert_eq!(HeapCap::cut(None, 60 * GIB), 60 * GIB);
        let why = cap.why();
        assert!(why.contains("heap 0, 31.35 GiB, the driver's budget 31.35 GiB"), "{why}");
        assert!(why.contains("at most 23.47 GiB, the heap less 7.84 GiB kept free"), "{why}");
    }

    #[test]
    fn the_heap_that_allows_least_is_the_cap() {
        // Without VK_EXT_memory_budget the heap's size counts.
        let size = gtt(None, None).size;
        assert_eq!(HeapCap::of(0, gtt(None, None)).cap, size - size / 4);
        // Other programs' use lowers the driver's budget, and the cap with it.
        let busy = HeapCap::of(1, gtt(Some(size - 8 * GIB), Some(0)));
        assert_eq!(busy.cap, size - 8 * GIB - size / 4);
        assert!(busy.why().contains("and what other programs hold"));
        let least = HeapCap::least([(0, gtt(Some(size), Some(0))), (1, busy.heap)]).unwrap();
        assert_eq!((least.ordinal, least.cap), (1, busy.cap));
        // A heap the process fills already leaves nothing.
        assert_eq!(HeapCap::of(0, gtt(Some(size), Some(size))).cap, 0);
        assert_eq!(HeapCap::least([]), None);
    }
}
