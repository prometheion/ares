//! On Vulkan, the engine's page-locked host memory is memory of the heap a device reads over the
//! bus (`ares_vulkan::Device::host_heap`): the driver's memory the host maps where one device
//! uses it, host pages each device imports where several do. On amdgpu that heap is the GTT,
//! half the machine's RAM by default, and every submission must be able to make all of it
//! resident: a plan that locks more than the heap holds loses the device at the first
//! submission past it (#346, a 33.4 GiB tier of experts in a 31.35 GiB heap). So on Vulkan
//! everything `--ram` covers that is page-locked (the tier of experts, K and V in RAM, the prompt
//! cache's locked part, the step buffers) is capped by what the heap allows: the driver's budget
//! for it (`VK_EXT_memory_budget`, which other programs' use lowers) or else its size, less what
//! this process already holds there, less a headroom that goes by the driver ([`headroom`]).
//! CUDA locks host memory without such a heap: no cap there.
//!
//! A device whose memory is the system's has one heap for both sides: there the cap is what the
//! plan leaves of the pool they share (`pool.rs`).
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
use super::devices::{Opened, driver_id};
use super::pool::Pool;

/// The share of the heap kept free beside the engine's page-locked memory (a quarter; less on
/// NVIDIA's own driver, [`NVIDIA_HEADROOM`]): the driver's own use of it (command buffers,
/// descriptors, what it moves out of a full VRAM) and on amdgpu TTM's limit of pages, which by
/// default equals the GTT's size, so that a heap filled to its size makes the kernel swap the
/// device's memory out under every submission.
const HEADROOM_SHARE: u64 = 4;

/// The most kept free of the heap on NVIDIA's own driver (NVK, Mesa's driver for the same cards,
/// keeps the quarter). There the heap is a limit of the driver's for each process, three quarters
/// of the RAM: filled to its size with memory the device reads, every submission went through at
/// full speed, and only the next allocation was refused (#568,
/// `docs/dev/experiments/vulkan-host-heap.md`). So this covers what the process allocates there
/// outside the engine's books, of which a few MiB of the driver's own were all that was seen. It
/// is more than that because a refused allocation ends a load or a step. The driver's budget is
/// the heap's size whatever other programs hold and however little RAM is free: what keeps the
/// machine its memory is not this cap but the engine's watch over it (`ares_runtime::Machine`),
/// as on CUDA.
const NVIDIA_HEADROOM: u64 = 512 << 20;

/// What is kept free of a heap of `size` bytes of a device with the driver `driver`
/// (`VkDriverId`).
fn headroom(driver: i32, size: u64) -> u64 {
    let share = size / HEADROOM_SHARE;
    match driver {
        driver_id::NVIDIA_PROPRIETARY => share.min(NVIDIA_HEADROOM),
        _ => share,
    }
}

/// What the host-visible heap of the devices of a load allows the engine to page-lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapCap {
    /// The device whose heap allows the least among the devices whose host heap is their own, and
    /// that heap; where only a pool sets the cap, the device whose pool it is.
    pub(crate) ordinal: u32,
    pub(crate) heap: HeapState,
    /// What the other engines of the process booked of that heap ([`Booking`]).
    pub(crate) others: u64,
    /// What is kept free of it ([`headroom`]); 0 where only a pool sets the cap.
    pub(crate) kept: u64,
    /// What the engine may page-lock under it.
    pub(crate) cap: u64,
    /// The pool the load shares with the host and the ordinal of the device whose pool it is,
    /// where its memory is the system's: then `cap` is what the plan leaves of it, or what the
    /// plain heap beside it allows, whichever is less.
    pub(crate) pool: Option<(u32, Pool)>,
    /// The smallest cap of the devices whose host heap is their own, where the load has a pool:
    /// `cap` never goes above it. `u64::MAX` without such a device.
    pub(crate) beside: u64,
}

/// What the cap of one device is worked out from.
#[derive(Debug, Clone, Copy)]
struct Side {
    ordinal: u32,
    /// The device's `VkDriverId`: what of a heap of its own is kept free goes by it.
    driver: i32,
    heap: HeapState,
    others: u64,
    pool: Option<Pool>,
}

impl HeapCap {
    /// The cap that `heap` of device `ordinal` with the driver `driver` (`VkDriverId`) sets:
    /// what the driver allows the process in it (its budget, never above its size), less what
    /// the process holds there (what it holds now, or what the other engines of the process
    /// booked of it, `others`, where that is more: they grow into their limits after their
    /// loads), less its [`headroom`].
    pub(crate) fn of((ordinal, driver): (u32, i32), heap: HeapState, others: u64) -> Self {
        let kept = headroom(driver, heap.size);
        let allows = heap.budget.unwrap_or(heap.size).min(heap.size);
        let cap = allows.saturating_sub(heap.usage.unwrap_or(0).max(others)).saturating_sub(kept);
        Self { ordinal, heap, others, kept, cap, pool: None, beside: u64::MAX }
    }

    /// The smallest cap of the `heaps` of the devices of a load (ordinal and driver, heap, and
    /// what the other engines booked of it); `None` without any (CUDA).
    pub(crate) fn least(
        heaps: impl IntoIterator<Item = ((u32, i32), HeapState, u64)>,
    ) -> Option<Self> {
        heaps
            .into_iter()
            .map(|(device, heap, others)| Self::of(device, heap, others))
            .min_by_key(|c| c.cap)
    }

    /// The cap of the Vulkan devices of `held`, with what the loaded engines booked of their
    /// heaps; `None` on CUDA. A device that shares the system's memory leaves the host what the
    /// model, whose files have `model` bytes, does not take of their pool. Another device with a
    /// host heap of its own keeps the cap of that heap: the smaller of the two holds.
    pub(crate) fn of_held(held: &[Held], model: u64) -> Option<Self> {
        Self::among(&sides(held), |_, pool| model.min(pool.device()))
    }

    /// The cap of the devices `sides`, where `taken` says what a model has of a device's pool.
    /// The devices whose host heap is their own (those without a pool, and those whose pool is
    /// not their heap) set `plain`; the pools set `pooled`. The smaller of the two holds, and
    /// `beside` keeps the cap of `plain` for the times after.
    fn among(sides: &[Side], taken: impl Fn(&Side, &Pool) -> u64) -> Option<Self> {
        let plain = Self::least(
            sides
                .iter()
                .filter(|s| s.pool.is_none() || !s.heap.device_local)
                .map(|s| ((s.ordinal, s.driver), s.heap, s.others)),
        );
        let pooled = sides
            .iter()
            .filter_map(|s| {
                let pool = s.pool?;
                Some(Self {
                    ordinal: s.ordinal,
                    heap: s.heap,
                    others: s.others,
                    kept: 0,
                    cap: pool.left(taken(s, &pool)),
                    beside: u64::MAX,
                    pool: Some((s.ordinal, pool)),
                })
            })
            .min_by_key(|c| c.cap);
        match (plain, pooled) {
            (Some(plain), Some(pooled)) => Some(Self {
                cap: plain.cap.min(pooled.cap),
                beside: plain.cap,
                pool: pooled.pool,
                ..plain
            }),
            (None, Some(pooled)) => Some(pooled),
            (plain, None) => plain,
        }
    }

    /// The cap when a plan gives the device that shares the host's memory `device_bytes`; the
    /// same cap without a pool.
    pub(crate) fn planned(self, device_bytes: u64) -> Self {
        match self.pool {
            Some((_, pool)) => Self { cap: pool.left(device_bytes).min(self.beside), ..self },
            None => self,
        }
    }

    /// `limit`, the bytes the engine would page-lock, cut to the cap.
    pub(crate) fn cut(cap: Option<&Self>, limit: u64) -> u64 {
        cap.map_or(limit, |c| limit.min(c.cap))
    }

    /// Why the cap is what it is, for the log and a refusal.
    pub(crate) fn why(&self) -> String {
        if let Some((_, pool)) = &self.pool {
            let less = match self.beside != u64::MAX && self.cap == self.beside {
                true => format!("; device {}'s own heap allows no more", self.ordinal),
                false => String::new(),
            };
            return format!(
                "{}; the engine page-locks at most {}{less}",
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
            Bytes(self.kept),
            if h.budget.is_some_and(|b| b < h.size) { " and what other programs hold" } else { "" },
        )
    }
}

/// The side of one device of `held`, where its host heap is known.
fn side_of(h: &Held) -> Option<Side> {
    let Opened::Vulkan(device, info) = &h.device else { return None };
    Some(Side {
        ordinal: info.ordinal,
        driver: device.info().driver_id,
        heap: device.host_heap()?,
        others: booked(info.ordinal),
        pool: h.pool,
    })
}

/// The sides of the Vulkan devices of `held` whose host heap is known.
fn sides(held: &[Held]) -> Vec<Side> {
    held.iter().filter_map(side_of).collect()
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
    /// `VkDriverId` of RADV, NVK and ANV, Mesa's drivers.
    const RADV: i32 = 3;
    const NVK: i32 = 24;
    const ANV: i32 = 6;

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
        let cap = HeapCap::least([((0, RADV), gtt(Some(size), Some(40 << 20)), 0)]).unwrap();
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
    fn on_nvidias_own_driver_the_heap_may_be_filled_but_for_a_small_rest() {
        // The GTX 1050 Ti in a container of 16 GiB (#568): heap 1, 12.00 GiB, and the driver's
        // budget is its size whatever others hold.
        let heap = HeapState {
            index: 1,
            size: 12 * GIB,
            budget: Some(12 * GIB),
            usage: Some(4 << 20),
            device_local: false,
        };
        let cap = |driver, heap, others| HeapCap::of((0, driver), heap, others);
        let nvidia = cap(driver_id::NVIDIA_PROPRIETARY, heap, 0);
        assert_eq!(nvidia.cap, 12 * GIB - (4 << 20) - NVIDIA_HEADROOM);
        let why = nvidia.why();
        assert!(why.contains("at most 11.50 GiB, the heap less 512.0 MiB kept free"), "{why}");
        // The same card through NVK, and a driver that says nothing (0), keep the quarter.
        for driver in [NVK, 0] {
            assert_eq!(cap(driver, heap, 0).cap, 9 * GIB - (4 << 20));
        }
        // A second model counts what the first may grow into, and the rest is kept once.
        let second = cap(driver_id::NVIDIA_PROPRIETARY, heap, 8 * GIB);
        assert_eq!(second.cap, 4 * GIB - NVIDIA_HEADROOM);
        // Beside a card of another vendor the smaller cap counts.
        let amd = HeapState { size: 8 * GIB, budget: Some(8 * GIB), usage: Some(0), ..heap };
        let both = [((0, driver_id::NVIDIA_PROPRIETARY), heap, 0), ((1, RADV), amd, 0)];
        let least = HeapCap::least(both).unwrap();
        assert_eq!((least.ordinal, least.cap), (1, 6 * GIB));
        // A heap so small that the rest would be more than a quarter of it keeps the quarter.
        let small = HeapState { size: GIB, budget: None, usage: None, ..heap };
        assert_eq!(cap(driver_id::NVIDIA_PROPRIETARY, small, 0).cap, GIB - GIB / 4);
    }

    #[test]
    fn the_heap_that_allows_least_is_the_cap() {
        // Without VK_EXT_memory_budget the heap's size counts.
        let size = gtt(None, None).size;
        assert_eq!(HeapCap::of((0, RADV), gtt(None, None), 0).cap, size - size / 4);
        // Other programs' use lowers the driver's budget, and the cap with it.
        let busy = HeapCap::of((1, RADV), gtt(Some(size - 8 * GIB), Some(0)), 0);
        assert_eq!(busy.cap, size - 8 * GIB - size / 4);
        assert!(busy.why().contains("and what other programs hold"));
        let least =
            HeapCap::least([((0, RADV), gtt(Some(size), Some(0)), 0), ((1, RADV), busy.heap, 0)])
                .unwrap();
        assert_eq!((least.ordinal, least.cap), (1, busy.cap));
        // A heap the process fills already leaves nothing.
        assert_eq!(HeapCap::of((0, RADV), gtt(Some(size), Some(size)), 0).cap, 0);
        assert_eq!(HeapCap::least([]), None);
    }

    #[test]
    fn a_second_model_counts_what_the_first_may_grow_into() {
        // #346 in the router: model A loads alone on the tester's card and may lock 23.51 GiB;
        // its fill leaves 10 GiB in the heap, and its tier and prompt cache grow later.
        let size = gtt(None, None).size;
        let first = HeapCap::of((0, RADV), gtt(Some(size), Some(0)), 0);
        assert_eq!(Bytes(first.cap).to_string(), "23.51 GiB");
        // Model B counts A's limit, not the 10 GiB A holds when B loads: nothing is left, since
        // A's limit and the quarter kept free take the heap.
        let second = HeapCap::of((0, RADV), gtt(Some(size), Some(10 * GIB)), first.cap);
        assert_eq!(second.cap, 0);
        let why = second.why();
        assert!(why.contains("the models loaded beside this one may page-lock 23.51 GiB"), "{why}");
        // Where A locked less: B gets what A's limit leaves, and A and B together stay under the
        // heap less its quarter.
        let second = HeapCap::of((0, RADV), gtt(Some(size), Some(2 * GIB)), 8 * GIB);
        assert_eq!(second.cap, size - 8 * GIB - size / 4);
        assert!(8 * GIB + second.cap <= size - size / 4);
        // What the process holds counts where it is more than the bookings.
        assert_eq!(
            HeapCap::of((0, RADV), gtt(Some(size), Some(12 * GIB)), 8 * GIB).cap,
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

    /// A unified device with a pool beside a card whose own host heap is the GTT: the smaller of
    /// the two caps holds, at the plan and when the plan puts more on the device.
    #[test]
    fn the_smaller_of_a_pool_and_a_cards_own_heap_holds() {
        let size = gtt(None, None).size;
        let heap_cap = size - size / HEADROOM_SHARE;
        let pool = Pool { bytes: 52 * GIB, host: 13 * GIB };
        let pooled = Side {
            ordinal: 0,
            driver: ANV,
            heap: HeapState {
                index: 0,
                size: pool.bytes,
                budget: Some(pool.bytes),
                usage: Some(0),
                device_local: true,
            },
            others: 0,
            pool: Some(pool),
        };
        let card = Side { ordinal: 1, driver: RADV, heap: gtt(None, None), others: 0, pool: None };
        let cap = |taken: u64| HeapCap::among(&[pooled, card], |_, _| taken).expect("two sides");
        // 40 GiB left of the pool: the card's own heap is the smaller cap.
        let forty = cap(12 * GIB);
        assert_eq!((forty.ordinal, forty.cap, forty.beside), (card.ordinal, heap_cap, heap_cap));
        assert!(forty.why().contains(&format!("device {}", card.ordinal)), "{}", forty.why());
        assert_eq!(forty.planned(10 * GIB).cap, heap_cap);
        assert_eq!(forty.planned(pool.bytes - 17 * GIB).cap, 17 * GIB);
        // 20 GiB left of the pool: the pool is the smaller cap, the plain heap keeps its ordinal
        // and the pool names its own device.
        let twenty = cap(32 * GIB);
        assert_eq!(twenty.cap, 20 * GIB);
        assert_eq!(twenty.ordinal, card.ordinal);
        assert_eq!(twenty.pool.map(|(ordinal, _)| ordinal), Some(pooled.ordinal));
        assert_eq!(twenty.planned(30 * GIB).cap, 22 * GIB);
        // The pool leaves more after the plan: the card's own heap holds and why names it.
        let back = twenty.planned(10 * GIB);
        assert_eq!(back.cap, heap_cap);
        assert!(back.why().contains(&format!("device {}", card.ordinal)), "{}", back.why());
    }

    /// The card beside a pool keeps free what its driver asks (#568), the pool nothing more.
    #[test]
    fn a_card_beside_a_pool_keeps_free_what_its_driver_asks() {
        let pool = Pool { bytes: 52 * GIB, host: 13 * GIB };
        let own = HeapState { size: 12 * GIB, budget: Some(12 * GIB), ..gtt(None, None) };
        let shared = HeapState { size: pool.bytes, device_local: true, ..own };
        let pooled = Side { ordinal: 0, driver: ANV, heap: shared, others: 0, pool: Some(pool) };
        let caps = |driver| {
            let card = Side { ordinal: 1, driver, heap: own, others: 0, pool: None };
            HeapCap::among(&[pooled, card], |_, _| 12 * GIB).expect("two sides")
        };
        let nvidia = caps(driver_id::NVIDIA_PROPRIETARY);
        assert_eq!((nvidia.cap, nvidia.kept), (12 * GIB - NVIDIA_HEADROOM, NVIDIA_HEADROOM));
        assert_eq!((caps(NVK).cap, caps(NVK).kept), (9 * GIB, 3 * GIB));
        let alone = HeapCap::among(&[pooled], |_, _| 12 * GIB).expect("a pool");
        assert_eq!((alone.cap, alone.kept), (40 * GIB, 0));
    }

    /// Without a pool among the devices the cap is the smallest of their heaps, as `least` gives.
    #[test]
    fn without_a_pool_the_cap_is_the_smallest_heaps() {
        let sides = [
            Side { ordinal: 0, driver: RADV, heap: gtt(None, None), others: 0, pool: None },
            Side {
                ordinal: 1,
                driver: driver_id::NVIDIA_PROPRIETARY,
                heap: gtt(Some(20 * GIB), Some(GIB)),
                others: 2 * GIB,
                pool: None,
            },
        ];
        let least = HeapCap::least(sides.iter().map(|s| ((s.ordinal, s.driver), s.heap, s.others)));
        let among = HeapCap::among(&sides, |_, _| panic!("no pool, no taken"));
        assert_eq!(among, least);
    }
}
