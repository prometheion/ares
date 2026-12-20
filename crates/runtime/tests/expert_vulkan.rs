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
    let bounced = rig.store.reader_stats().bounced;
    eprintln!("chunks read through a buffer: {bounced}");
    assert_eq!(
        bounced > 0,
        !device.imports_host_pages(),
        "the reads reach driver memory through a buffer, and the process's own pages directly"
    );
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
