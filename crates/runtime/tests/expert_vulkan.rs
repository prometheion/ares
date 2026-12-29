//! The expert store's RAM tier on a real Vulkan device: the engine's own locker
//! (`PinnedRam::expert_pieces`) locks or allocates each piece for it, as the load does. Where the
//! device takes host pages (NVIDIA, Mesa's lavapipe) the pieces lie in the region; where it takes
//! none (AMD's drivers, or `ARES_TEST_VULKAN_HOST_PAGES=allocated` on any device, #438) each
//! piece is memory the driver allocated, the reads of the file reach it through a buffer, and
//! the store works on it as before.
//!
//! They open the GPU, so they run only when asked:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-runtime --test expert_vulkan -- --test-threads=1
//! ARES_TEST_VULKAN=1 ARES_TEST_VULKAN_HOST_PAGES=allocated \
//!     cargo test -p ares-runtime --test expert_vulkan -- --test-threads=1
//! ```

use std::sync::OnceLock;
use std::time::Duration;

use ares_gpu::{DevicePtr, Gpu, HostDevice, Stream, Vulkan};
use ares_runtime::PinnedRam;

mod expert_rig;

use expert_rig::*;

/// The device of the tests, opened once and never closed: the NVIDIA driver has crashed when a
/// device was destroyed at exit (`docs/dev/architecture/vulkan.md`).
fn vulkan() -> Option<&'static ares_vulkan::Device> {
    static DEVICE: OnceLock<Option<ares_vulkan::Device>> = OnceLock::new();
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
        return None;
    }
    DEVICE
        .get_or_init(|| {
            let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
            let device = ordinals.first().map(|o| ares_vulkan::Device::open(*o).expect("open"));
            match &device {
                Some(device) => {
                    eprintln!("{}: host memory: {}", device.info().name, device.host_rule())
                }
                None => eprintln!("skipped: the switches leave no device"),
            }
            device
        })
        .as_ref()
}

#[test]
fn the_tier_the_engines_locker_makes_serves_experts_and_gives_pieces_back_and_takes_them() {
    let Some(device) = vulkan() else { return };
    let ram = PinnedRam::new(1 << 30);
    let mut rig = rig_locked(3, 8, (3, 8), ram.expert_pieces(device), recent_first);
    let whole = rig.store.ram_bytes().0;
    assert_eq!(ram.experts(), whole, "the books hold what the tier holds");
    // Eight experts per layer pass through RAM: read from the file into the pieces (through a
    // buffer where the driver's memory takes no direct read), and uploaded to VRAM from them.
    for pair in [[0, 1], [2, 3], [4, 5], [6, 7], [6, 7], [0, 1]] {
        rig.step(&[&pair[..], &pair[..], &pair[..]]);
    }
    // The process's own pages take direct reads, so none goes through a buffer. The driver's
    // memory takes them or not by its mapping: amdgpu's refuses with EFAULT (`bounced` counts
    // the chunks that went through a buffer then, which `ares-io`'s tests hold with an injected
    // fault), NVIDIA's takes them, also where the switch makes its memory the rule.
    let bounced = rig.store.reader_stats().bounced;
    eprintln!("chunks read through a buffer: {bounced}");
    if device.imports_host_pages() {
        assert_eq!(bounced, 0, "the process's own pages take direct reads");
    }
    rig.store.take_stats();

    // Half of it must go: the pieces' memory is freed once their releases are dropped.
    rig.store.set_ram_target(whole / 2);
    let given = rig.store.shrink_ram(Duration::from_secs(5)).unwrap();
    assert!(given > 0);
    let held = rig.store.ram_bytes().0;
    assert!(held <= whole / 2);
    let released = rig.store.take_released();
    assert_eq!(released.len(), given);
    assert_eq!(ram.experts(), whole, "a release still holds its booking");
    drop(released);
    assert_eq!(ram.experts(), held, "and gives it back with the memory");
    // What stayed is where the store looks for it, with the file's bytes (the step checks them
    // in VRAM).
    for pair in [[6, 7], [2, 3], [0, 1]] {
        rig.step(&[&pair[..], &pair[..], &pair[..]]);
    }
    assert!(rig.store.take_stats().miss_from_ram > 0, "the tier served from RAM");

    // Taken again: new memory, empty slots, and what is read next lands in it.
    rig.store.set_ram_target(u64::MAX);
    assert_eq!(rig.store.grow_ram(usize::MAX).unwrap(), given);
    assert_eq!(rig.store.ram_bytes().0, whole);
    assert_eq!(ram.experts(), whole);
    for pair in [[8, 9], [10, 11], [12, 13], [2, 3], [8, 9]] {
        rig.step(&[&pair[..], &pair[..], &pair[..]]);
    }
}

#[test]
fn a_limit_with_no_room_for_a_piece_leaves_the_tier_as_it_is_on_the_device() {
    let Some(device) = vulkan() else { return };
    let whole = {
        let probe = PinnedRam::new(1 << 30);
        rig_locked(3, 8, (3, 8), probe.expert_pieces(device), recent_first).store.ram_bytes().0
    };
    // The limit holds half of the tier's pieces: the store starts with what the books allow.
    let ram = PinnedRam::new(whole / 2);
    let mut rig = rig_locked(3, 8, (3, 8), ram.expert_pieces(device), recent_first);
    let held = rig.store.ram_bytes().0;
    assert!(held > 0 && held <= whole / 2, "{held} of {whole}");
    assert_eq!(ram.experts(), held);
    for pair in [[0, 1], [2, 3], [4, 5], [0, 1]] {
        rig.step(&[&pair[..], &pair[..], &pair[..]]);
    }
    rig.store.set_ram_target(u64::MAX);
    assert_eq!(rig.store.grow_ram(usize::MAX).unwrap(), 0, "the limit has no room: no error");
    assert_eq!(rig.store.ram_bytes().0, held);
}

/// #568: past the cap of the memory the device reaches the engine's locker gives the tier's
/// pieces ordinary memory. The device never gets an address in them, the experts go up and down
/// through staging with the file's bytes, K and V find their room under the cap, and the tier goes on beside them in ordinary memory.
#[test]
fn past_the_cap_the_tier_goes_on_in_ordinary_memory_on_the_device() {
    let Some(device) = vulkan() else { return };
    let tune = |config: &mut ares_runtime::expert_store::StoreConfig| {
        recent_first(config);
        config.staging_slots = 4;
    };
    let whole = {
        let probe = PinnedRam::new(1 << 30);
        rig_locked(3, 8, (3, 9), probe.expert_pieces(device), tune).store.ram_bytes().0
    };
    let ram = PinnedRam::new(1 << 30);
    ram.cap_visible(whole / 2);
    let mut rig = rig_locked(3, 8, (3, 9), ram.expert_pieces(device), tune);
    assert_eq!(rig.store.ram_bytes().0, whole, "all of it, as without the cap");
    let ordinary = rig.store.ordinary_slots().1;
    assert!(ordinary >= whole / 2 && ordinary < whole, "{ordinary} of {whole}");
    assert_eq!((ram.experts(), ram.experts_ordinary()), (whole, ordinary));
    let steps = |rig: &mut Rig| {
        for pair in [[0, 1], [2, 3], [4, 5], [6, 7], [0, 1], [4, 5], [2, 3], [6, 7], [0, 1]] {
            rig.step(&[&pair[..], &pair[..], &pair[..]]);
        }
    };
    steps(&mut rig);
    let stats = rig.store.take_stats();
    assert!(stats.staged_uploads > 0 && stats.miss_from_ram > 0, "{stats:?}");

    // K and V take half of what the tier has under the cap.
    let need = rig.store.visible_bytes() / 2;
    ram.set_context_target(need);
    rig.store.set_visible_target(ram.experts_visible_most());
    assert!(rig.store.shrink_ram(Duration::from_secs(5)).unwrap() > 0);
    drop(rig.store.take_released());
    let region = ram.context_region(device, need as usize).unwrap();
    let locks = match region.in_place() {
        true => region.lock(0, need as usize).map(|lock| vec![lock]),
        false => region.lock_piece(&[(0, need as usize)]),
    };
    let locks = locks.unwrap_or_else(|e| panic!("{e:?}"));
    rig.store.set_ram_target(whole);
    rig.store.grow_ram(usize::MAX).unwrap();
    assert_eq!(rig.store.ram_bytes().0, whole);
    assert!(rig.store.ordinary_slots().1 > ordinary);
    steps(&mut rig);
    drop((locks, region, rig));
    assert_eq!((ram.used(), ram.experts_ordinary()), (0, 0), "all of it is given back");
}

/// The K/V beyond VRAM: a piece over the layers of a far pool is locked the way the device takes
/// it, one lock per layer (a lock each where it takes host pages, a share of one allocation of
/// the driver's where it takes none, #438). The device reads and writes each lock's bytes at the
/// address it names, the locks do not overlap, the books hold the piece until its last lock is
/// dropped, and a refused piece is `ContextShort`, not an error.
#[test]
fn a_piece_of_k_and_v_over_all_layers_is_locked_written_and_given_back_on_the_device() {
    let Some(device) = vulkan() else { return };
    let ram = PinnedRam::new(1 << 30);
    const PAGE: usize = 4096;
    // Three layers, each with its own bytes of a piece, at the places a far pool puts them.
    let spans = [(0, 5 * PAGE), (64 * PAGE, 3 * PAGE), (128 * PAGE, 7 * PAGE)];
    let total: usize = spans.iter().map(|(_, len)| len).sum();
    let region = ram.context_region(device, 256 * PAGE).unwrap();
    let in_place = region.in_place();
    assert_eq!(in_place, device.imports_host_pages());
    let locks: Vec<_> = if in_place {
        spans
            .iter()
            .map(|(at, len)| region.lock(*at, *len).unwrap_or_else(|e| panic!("{e:?}")))
            .collect()
    } else {
        region.lock_piece(&spans).unwrap_or_else(|e| panic!("{e:?}"))
    };
    assert_eq!(ram.context(), total as u64, "the books hold the piece");
    let ptrs: Vec<DevicePtr> = locks.iter().map(|lock| lock.device_ptr()).collect();
    assert!(ptrs.iter().all(|p| *p != DevicePtr::NULL), "{ptrs:?}");

    let stream = <Vulkan as Gpu>::Stream::new(device).unwrap();
    let host = HostDevice::from(device);
    let mut staging = host.pinned_for_device(7 * PAGE).unwrap();
    // New memory reads as zeros, the layers' bytes lie apart, and each is read where it was
    // written.
    for (layer, (lock, (_, len))) in locks.iter().zip(&spans).enumerate() {
        staging.fill(0xEE);
        // SAFETY: `len` bytes of the staging memory and of the lock's memory; the stream is
        // synchronized before either is read.
        unsafe {
            Stream::<Vulkan>::copy_to_host(&stream, staging.as_mut_ptr(), lock.device_ptr(), *len)
                .unwrap();
            Stream::<Vulkan>::synchronize(&stream).unwrap();
        }
        assert!(staging[..*len].iter().all(|b| *b == 0), "layer {layer} was not zero");
        staging[..*len].fill(0x10 + layer as u8);
        // SAFETY: as above.
        unsafe {
            Stream::<Vulkan>::copy_from_host(&stream, lock.device_ptr(), staging.as_ptr(), *len)
                .unwrap();
            Stream::<Vulkan>::synchronize(&stream).unwrap();
        }
    }
    for (layer, (lock, (_, len))) in locks.iter().zip(&spans).enumerate() {
        staging.fill(0);
        // SAFETY: as above.
        unsafe {
            Stream::<Vulkan>::copy_to_host(&stream, staging.as_mut_ptr(), lock.device_ptr(), *len)
                .unwrap();
            Stream::<Vulkan>::synchronize(&stream).unwrap();
        }
        assert!(
            staging[..*len].iter().all(|b| *b == 0x10 + layer as u8),
            "layer {layer} was overwritten by another"
        );
    }
    // Pages locked in place are unbooked one lock at a time; the driver's memory of a piece is
    // held until the last of its locks is dropped.
    let mut locks = locks;
    drop(locks.pop());
    let after_one = if in_place { total - spans[2].1 } else { total };
    assert_eq!(ram.context(), after_one as u64);
    drop(locks);
    assert_eq!(ram.context(), 0, "the books are free once the locks are");

    // A limit with no room for the piece says so as a shortfall.
    let small = PinnedRam::new(PAGE as u64);
    let region = small.context_region(device, 256 * PAGE).unwrap();
    let refused = if region.in_place() {
        region.lock(spans[2].0, spans[2].1).map(|_| ())
    } else {
        region.lock_piece(&spans).map(|_| ())
    };
    assert!(matches!(refused, Err(Ok(_))), "{refused:?}");
    assert_eq!(small.context(), 0);
}
