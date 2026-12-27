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
//!
//! A device whose memory is the system's has one heap for both sides: there the cap is what the
//! model leaves of the pool they share (`pool.rs`).
//!
//! Several models of one process (the router) share the heap. What an engine holds there grows
//! after its load (the tier of experts and the prompt cache fill up to its limit), so what the
//! process holds when the next model loads says too little: every loaded engine books its
//! page-locked limit on the heaps of its devices ([`Booking`], for as long as its model is
//! loaded), and a load's cap counts those bookings as held where they are more than the driver
//! reports.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ares_core::units::Bytes;
use ares_vulkan::HeapState;

use super::Held;
use super::devices::Opened;
use super::pool::Pool;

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
    /// What the other engines of the process booked of that heap ([`Booking`]).
    pub(crate) others: u64,
    /// What the engine may page-lock under it.
    pub(crate) cap: u64,
    /// The pool the device shares with the host, where its memory is the system's: then the cap
    /// is what the device leaves of it.
    pub(crate) pool: Option<Pool>,
}

impl HeapCap {
    /// The cap that `heap` of device `ordinal` sets: what the driver allows the process in it
    /// (its budget, never above its size), less what the process holds there (what it holds
    /// now, or what the other engines of the process booked of it, `others`, where that is
    /// more: they grow into their limits after their loads), less [`HEADROOM_SHARE`] of its
    /// size.
    pub(crate) fn of(ordinal: u32, heap: HeapState, others: u64) -> Self {
        let allows = heap.budget.unwrap_or(heap.size).min(heap.size);
        let cap = allows
            .saturating_sub(heap.usage.unwrap_or(0).max(others))
            .saturating_sub(heap.size / HEADROOM_SHARE);
        Self { ordinal, heap, others, cap, pool: None }
    }

    /// The smallest cap of the `heaps` of the devices of a load (ordinal, heap, and what the
    /// other engines booked of it); `None` without any (CUDA).
    pub(crate) fn least(heaps: impl IntoIterator<Item = (u32, HeapState, u64)>) -> Option<Self> {
        heaps
            .into_iter()
            .map(|(ordinal, heap, others)| Self::of(ordinal, heap, others))
            .min_by_key(|c| c.cap)
    }

    /// The cap of the Vulkan devices of `held`, with what the loaded engines booked of their
    /// heaps; `None` on CUDA. A device that shares the system's memory leaves the host what the
    /// model, whose files have `model` bytes, does not take of their pool.
    pub(crate) fn of_held(held: &[Held], model: u64) -> Option<Self> {
        Self::of_pool(held, |_, pool| Some(model.min(pool.device()))).or_else(|| {
            Self::least(vulkan(held).filter_map(|(ordinal, device)| {
                Some((ordinal, device.host_heap()?, booked(ordinal)))
            }))
        })
    }

    /// The cap once the model is on the devices of `held`: of a pool the device shares with the
    /// host what the model left, else `cap`, the plan's.
    pub(crate) fn once_built(cap: Option<Self>, held: &[Held]) -> Option<Self> {
        Self::of_pool(held, |h, _| Some(h.taken().ok()?.0)).or(cap)
    }

    /// The cap that the pools of the devices of `held` set that share the system's memory,
    /// where a model has `taken` of a device's; `None` without such a device.
    fn of_pool(held: &[Held], taken: impl Fn(&Held, &Pool) -> Option<u64>) -> Option<Self> {
        held.iter()
            .filter_map(|h| {
                let (Opened::Vulkan(device, info), Some(pool)) = (&h.device, h.pool) else {
                    return None;
                };
                Some(Self {
                    ordinal: info.ordinal,
                    heap: device.host_heap()?,
                    others: booked(info.ordinal),
                    cap: pool.left(taken(h, &pool)?),
                    pool: Some(pool),
                })
            })
            .min_by_key(|c| c.cap)
    }

    /// `limit`, the bytes the engine would page-lock, cut to the cap.
    pub(crate) fn cut(cap: Option<&Self>, limit: u64) -> u64 {
        cap.map_or(limit, |c| limit.min(c.cap))
    }

    /// Why the cap is what it is, for the log and a refusal.
    pub(crate) fn why(&self) -> String {
        if let Some(pool) = &self.pool {
            return format!(
                "device {}: {}, of which it leaves the host {}",
                self.ordinal,
                pool.why(),
                Bytes(self.cap)
            );
        }
        let h = &self.heap;
        format!(
            "on Vulkan page-locked memory is memory of the heap device {} reads over the bus \
             (heap {}, {}{}{}{}), which every submission must be able to make resident: the \
             engine page-locks at most {}, the heap less {} kept free{}",
            self.ordinal,
            h.index,
            Bytes(h.size),
            h.budget.map_or(String::new(), |b| format!(", the driver's budget {}", Bytes(b))),
            match h.usage {
                Some(held) if held > 0 => format!(", of which this process holds {}", Bytes(held)),
                _ => String::new(),
            },
            match self.others {
                0 => String::new(),
                booked => format!(
                    ", and the models loaded beside this one may page-lock {} of it as they fill \
                     up",
                    Bytes(booked)
                ),
            },
            Bytes(self.cap),
            Bytes(h.size / HEADROOM_SHARE),
            if h.budget.is_some_and(|b| b < h.size) { " and what other programs hold" } else { "" },
        )
    }
}

/// The Vulkan devices of `held`, by ordinal.
fn vulkan(held: &[Held]) -> impl Iterator<Item = (u32, &ares_vulkan::Device)> {
    held.iter().filter_map(|h| match &h.device {
        Opened::Vulkan(device, info) => Some((info.ordinal, device)),
        Opened::Cuda(_) => None,
    })
}

/// What the loaded engines of the process booked of the host heaps of Vulkan devices: the
/// booking's number, the device's ordinal, and the bytes.
static BOOKED: Mutex<Vec<(u64, u32, u64)>> = Mutex::new(Vec::new());

/// The number of the next booking.
static NEXT: AtomicU64 = AtomicU64::new(0);

/// What the loaded engines booked of the host heap of Vulkan device `ordinal`.
fn booked(ordinal: u32) -> u64 {
    let booked = BOOKED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    booked.iter().filter(|(_, o, _)| *o == ordinal).map(|(_, _, bytes)| bytes).sum()
}

/// An engine's page-locked limit, booked on the host heaps of its Vulkan devices for as long
/// as its model is loaded (it is dropped with the model): the next load's cap counts it
/// ([`HeapCap::of_held`]). Loads run one at a time, so a load books once it has started.
#[derive(Debug)]
pub(crate) struct Booking(u64);

impl Booking {
    /// Books `bytes` on the host heap of every Vulkan device of `held`; `None` on CUDA.
    pub(crate) fn of(held: &[Held], bytes: u64) -> Option<Self> {
        Self::on(vulkan(held).map(|(ordinal, _)| ordinal), bytes)
    }

    /// Books `bytes` on the host heap of each Vulkan device of `ordinals`; `None` without any.
    fn on(ordinals: impl IntoIterator<Item = u32>, bytes: u64) -> Option<Self> {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut booked = BOOKED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = booked.len();
        booked.extend(ordinals.into_iter().map(|ordinal| (id, ordinal, bytes)));
        // Made only when booked: a booking dropped here would wait for the lock held.
        (booked.len() > before).then(|| Self(id))
    }
}

impl Drop for Booking {
    fn drop(&mut self) {
        let mut booked = BOOKED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        booked.retain(|(id, _, _)| *id != self.0);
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
        let cap = HeapCap::least([(0, gtt(Some(size), Some(40 << 20)), 0)]).unwrap();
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
        assert_eq!(HeapCap::of(0, gtt(None, None), 0).cap, size - size / 4);
        // Other programs' use lowers the driver's budget, and the cap with it.
        let busy = HeapCap::of(1, gtt(Some(size - 8 * GIB), Some(0)), 0);
        assert_eq!(busy.cap, size - 8 * GIB - size / 4);
        assert!(busy.why().contains("and what other programs hold"));
        let least = HeapCap::least([(0, gtt(Some(size), Some(0)), 0), (1, busy.heap, 0)]).unwrap();
        assert_eq!((least.ordinal, least.cap), (1, busy.cap));
        // A heap the process fills already leaves nothing.
        assert_eq!(HeapCap::of(0, gtt(Some(size), Some(size)), 0).cap, 0);
        assert_eq!(HeapCap::least([]), None);
    }

    #[test]
    fn a_second_model_counts_what_the_first_may_grow_into() {
        // #346 in the router: model A loads alone on the tester's card and may lock 23.51 GiB;
        // its fill leaves 10 GiB in the heap, and its tier and prompt cache grow later.
        let size = gtt(None, None).size;
        let first = HeapCap::of(0, gtt(Some(size), Some(0)), 0);
        assert_eq!(Bytes(first.cap).to_string(), "23.51 GiB");
        // Model B counts A's limit, not the 10 GiB A holds when B loads: nothing is left, since
        // A's limit and the quarter kept free take the heap.
        let second = HeapCap::of(0, gtt(Some(size), Some(10 * GIB)), first.cap);
        assert_eq!(second.cap, 0);
        let why = second.why();
        assert!(why.contains("the models loaded beside this one may page-lock 23.51 GiB"), "{why}");
        // Where A locked less: B gets what A's limit leaves, and A and B together stay under the
        // heap less its quarter.
        let second = HeapCap::of(0, gtt(Some(size), Some(2 * GIB)), 8 * GIB);
        assert_eq!(second.cap, size - 8 * GIB - size / 4);
        assert!(8 * GIB + second.cap <= size - size / 4);
        // What the process holds counts where it is more than the bookings.
        assert_eq!(
            HeapCap::of(0, gtt(Some(size), Some(12 * GIB)), 8 * GIB).cap,
            size - 12 * GIB - size / 4
        );
    }

    #[test]
    fn a_booking_holds_while_its_model_is_loaded() {
        // Ordinals no other test books.
        let (a, b) = (9_001, 9_002);
        let first = Booking::on([a, b], 8 * GIB).unwrap();
        let second = Booking::on([a], 2 * GIB).unwrap();
        assert_eq!((booked(a), booked(b)), (10 * GIB, 8 * GIB));
        drop(first);
        assert_eq!((booked(a), booked(b)), (2 * GIB, 0));
        drop(second);
        assert_eq!(booked(a), 0);
        // CUDA: no Vulkan device, no booking.
        assert!(Booking::on([], GIB).is_none());
    }
}
