//! A RAM tier that goes on in ordinary memory, which the devices do not reach (#568): what a step
//! needs comes from there with the same bytes, through staging, and never by an address given to
//! the device; the pieces the devices reach are taken first and the ordinary ones given up first.

use std::time::{Duration, Instant};

use ares_runtime::expert_store::{FillOrder, FillPace};
use ares_runtime::testing::CappedLocker;

mod expert_rig;

use expert_rig::*;

/// A tier of 8 slots per layer in pieces of 3 slots (8 pieces and staging), of which the devices
/// reach the first `reached`, with `staging` staging slots.
fn rig_capped(reached: usize, staging: u32, displaced: bool) -> (Rig, CappedLocker) {
    let locker = match displaced {
        true => CappedLocker::displaced(usize::MAX),
        false => CappedLocker::new(usize::MAX),
    };
    let tune = |config: &mut _| {
        recent_first(config);
        config.staging_slots = staging;
    };
    // How large the pieces are is the plan's business: asked with room for all.
    let whole = rig_locked(3, 8, (3, 9), Box::new(locker.clone()), tune).store.ram_bytes().0;
    assert_eq!(locker.ordinary(), 0, "with room for all of it nothing is ordinary memory");
    locker.set_cap(whole as usize * reached / 8);
    let mut rig = rig_locked(3, 8, (3, 9), Box::new(locker.clone()), tune);
    rig.store.device_mut(0).reaches(&locker);
    assert_eq!(rig.store.ram_bytes().0, whole, "the tier is as large as without the cap");
    assert_eq!(rig.store.ordinary_slots().1, locker.ordinary() as u64);
    (rig, locker)
}

/// The tier takes pieces until it holds `whole` bytes again. What it gave up can wait for a test
/// beside this one before it is back: the gate of page-locked memory is the process's.
fn grow_to(rig: &mut Rig, whole: u64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while rig.store.ram_bytes().0 < whole {
        rig.store.grow_ram(usize::MAX).unwrap();
        assert!(Instant::now() < deadline, "{} of {whole}", rig.store.ram_bytes().0);
        std::thread::sleep(Duration::from_micros(300));
    }
}

/// Steps through more experts than VRAM holds, so that they go up from RAM and down to it; every
/// step checks the bytes in the device's slots.
fn steps(rig: &mut Rig) {
    for pair in [[0, 1], [2, 3], [4, 5], [6, 7], [0, 1], [4, 5], [2, 3], [6, 7], [8, 9], [0, 1]] {
        rig.step(&[&pair[..], &pair[..], &pair[..]]);
    }
}

#[test]
fn a_tier_past_the_devices_memory_brings_the_same_experts() {
    for displaced in [false, true] {
        let (mut rig, locker) = rig_capped(4, 4, displaced);
        assert!(locker.ordinary() > 0);
        steps(&mut rig);
        let stats = rig.store.take_stats();
        assert!(stats.staged_uploads > 0, "{stats:?}");
        assert!(stats.uploads > stats.staged_uploads, "the others go up as they lie: {stats:?}");
        assert!(stats.miss_from_ram > 0, "{stats:?}");
    }
}

/// An expert that VRAM evicts comes down into a slot of ordinary memory through staging, and goes
/// up again with its bytes: the file is not read for it.
#[test]
fn what_vram_evicts_comes_down_into_ordinary_memory() {
    let (mut rig, _) = rig_capped(2, 4, false);
    // RAM takes the read, VRAM the upload; then RAM's copy goes, and the eviction from VRAM
    // brings it back down.
    for round in 0..4u32 {
        for first in (0..EXPERTS).step_by(2) {
            let pair = [first, (first + 1 + 2 * round) % EXPERTS];
            rig.step(&[&pair[..], &pair[..], &pair[..]]);
        }
    }
    let stats = rig.store.take_stats();
    assert!(stats.demotions > 0 && stats.staged_uploads > 0, "{stats:?}");
}

#[test]
fn ordinary_pieces_go_first_and_come_last() {
    let (mut rig, locker) = rig_capped(4, 4, false);
    steps(&mut rig);
    let (whole, ordinary) = (rig.store.ram_bytes().0, rig.store.ordinary_slots().1);
    let visible = rig.store.visible_bytes();
    assert_eq!(whole, visible + ordinary);
    // The machine wants a piece back: an ordinary one.
    rig.store.set_ram_target(whole - 1);
    assert_eq!(rig.store.shrink_ram(Duration::ZERO).unwrap(), 1);
    drop(rig.store.take_released());
    assert_eq!(rig.store.visible_bytes(), visible);
    assert!(rig.store.ordinary_slots().1 < ordinary);
    // Free again, and the devices reach more by now: the piece is one of theirs.
    locker.set_cap(usize::MAX);
    rig.store.set_ram_target(whole);
    grow_to(&mut rig, whole);
    let more = rig.store.visible_bytes();
    assert!(more > visible);
    steps(&mut rig);
    // It lies behind the ordinary ones, and still one of those goes first.
    rig.store.set_ram_target(whole - 1);
    assert_eq!(rig.store.shrink_ram(Duration::ZERO).unwrap(), 1);
    assert_eq!(rig.store.visible_bytes(), more);
}

/// K and V need the memory the devices reach: the tier gives of that, although it may hold as
/// much as it does, and takes ordinary memory for it.
#[test]
fn the_tier_gives_the_devices_memory_back_and_goes_on_in_ordinary_memory() {
    let (mut rig, locker) = rig_capped(6, 4, false);
    steps(&mut rig);
    let (whole, visible) = (rig.store.ram_bytes().0, rig.store.visible_bytes());
    rig.store.set_ram_target(whole);
    rig.store.set_visible_target(Some(visible / 2));
    let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let told = heard.clone();
    rig.store.on_shrink(Box::new(move |shrink| told.lock().unwrap().push(shrink.visible)));
    assert!(rig.store.shrink_ram(Duration::ZERO).unwrap() > 0);
    assert_eq!(*heard.lock().unwrap(), [true]);
    drop(rig.store.take_released());
    let less = rig.store.visible_bytes();
    assert!(less <= visible / 2);
    assert_eq!(rig.store.ram_bytes().0 - less, whole - visible, "no ordinary piece went");
    locker.set_cap(less as usize);
    grow_to(&mut rig, whole);
    assert_eq!((rig.store.ram_bytes().0, rig.store.visible_bytes()), (whole, less));
    assert!(!rig.store.ram_is_over());
    steps(&mut rig);
}

/// K and V want more of the devices' memory than the tier can give, and the machine wants memory
/// back beside them: the ordinary pieces go to the machine, and what the tier is stuck with of the
/// devices' memory alone is not told as its floor.
#[test]
fn ordinary_memory_goes_to_the_machine_when_no_piece_the_devices_reach_can() {
    let (mut rig, _) = rig_capped(4, 4, false);
    steps(&mut rig);
    let whole = rig.store.ram_bytes().0;
    rig.store.set_ram_target(whole);
    rig.store.set_visible_target(Some(0));
    rig.store.shrink_ram(Duration::ZERO).unwrap();
    drop(rig.store.take_released());
    let ordinary = rig.store.ordinary_slots().1;
    assert!(rig.store.ram_is_over() && ordinary > 0);
    assert_eq!((rig.store.ram_at_floor(), rig.store.ram_floor()), (true, None));
    // One piece, then all of it.
    let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let told = heard.clone();
    rig.store.on_shrink(Box::new(move |shrink| told.lock().unwrap().push(shrink.visible)));
    rig.store.set_ram_target(rig.store.ram_bytes().0 - 1);
    assert_eq!(rig.store.shrink_ram(Duration::ZERO).unwrap(), 1);
    assert_eq!((rig.store.ram_at_floor(), rig.store.ram_floor()), (true, None));
    rig.store.set_ram_target(1);
    assert!(rig.store.shrink_ram(Duration::ZERO).unwrap() > 0);
    assert_eq!(*heard.lock().unwrap(), [false, false], "to the machine, not to K and V");
    drop(rig.store.take_released());
    let held = rig.store.ram_bytes().0;
    assert!(rig.store.ordinary_slots().1 < ordinary);
    assert_eq!(rig.store.ram_floor(), Some(held), "now it has nothing more to give");
    steps(&mut rig);
}

/// A shrink that only the devices' memory was over does not say the tier is at its floor while
/// the whole tier is within its target; a shrink that leaves it over its target and with nothing
/// more to give does, as `ram_floor` has it.
#[test]
fn a_shrink_is_at_its_floor_only_when_the_tier_keeps_more_than_its_target() {
    let (mut rig, _) = rig_capped(4, 4, false);
    steps(&mut rig);
    let whole = rig.store.ram_bytes().0;
    rig.store.set_ram_target(whole);
    let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let told = heard.clone();
    rig.store.on_shrink(Box::new(move |shrink| told.lock().unwrap().push(shrink)));
    rig.store.set_visible_target(Some(0));
    assert!(rig.store.shrink_ram(Duration::ZERO).unwrap() > 0);
    {
        let heard = heard.lock().unwrap();
        assert_eq!(heard.len(), 1);
        assert!(!heard[0].at_floor, "the whole tier is within its target: {:?}", heard[0]);
        assert_eq!((rig.store.ram_at_floor(), rig.store.ram_floor()), (true, None));
    }
    drop(rig.store.take_released());
    rig.store.set_ram_target(1);
    assert!(rig.store.shrink_ram(Duration::ZERO).unwrap() > 0);
    let heard = heard.lock().unwrap();
    let last = heard.last().unwrap();
    assert_eq!(heard.len(), 2, "{heard:?}");
    assert_eq!(last.at_floor, rig.store.ram_floor().is_some(), "{last:?}");
    assert!(last.at_floor, "the tier keeps more than its target: {:?}", last);
    assert_eq!(rig.store.ram_floor(), Some(rig.store.ram_bytes().0));
}

/// A fill starts more uploads at once than staging holds: those for which there is no room wait, and
/// all it meant for VRAM gets there.
#[test]
fn a_fill_waits_for_staging_and_leaves_nothing_it_meant_for_vram() {
    let locker = CappedLocker::new(usize::MAX);
    let tune = |config: &mut _| {
        recent_first(config);
        config.staging_slots = 2;
    };
    let whole = rig_locked(8, 8, (3, 9), Box::new(locker.clone()), tune).store.ram_bytes().0;
    locker.set_cap(whole as usize / 5);
    let mut rig = rig_locked(8, 8, (3, 9), Box::new(locker.clone()), tune);
    rig.store.device_mut(0).reaches(&locker);
    assert!(rig.store.ordinary_slots().0 > 2 * LAYERS);
    let all: Vec<(usize, Vec<u32>)> = (0..LAYERS).map(|layer| (layer, (0..7).collect())).collect();
    let mut fill = rig.store.plan_listed_fill(&all, FillOrder::File);
    let deadline = Instant::now() + Duration::from_secs(20);
    while !(fill.is_done() && rig.store.is_quiet()) {
        rig.store.advance_fill(&mut fill, FillPace::START).unwrap();
        // The device copies one thing at a time, slower than the reads come in.
        rig.store.device_mut(0).run(1);
        assert!(Instant::now() < deadline, "the fill does not end: {fill:?}");
        std::thread::sleep(Duration::from_micros(300));
    }
    assert_eq!((fill.stats().vram, fill.stats().dropped), (7 * LAYERS as u64, 0));
    assert!(rig.store.stats().staged_uploads > 2);
    (0..LAYERS).for_each(|layer| (0..7).for_each(|expert| rig.assert_usable(layer, expert)));
}

/// Without staging a copy of ordinary memory has no way to a device: the tier takes none.
#[test]
fn a_store_without_staging_takes_no_ordinary_memory() {
    for staging in [0, 1] {
        let locker = CappedLocker::new(usize::MAX);
        let tune = |config: &mut _| {
            recent_first(config);
            config.staging_slots = staging;
        };
        let whole = rig_locked(3, 8, (3, 9), Box::new(locker.clone()), tune).store.ram_bytes().0;
        locker.set_cap(whole as usize * 2 / 3);
        let mut rig = rig_locked(3, 8, (3, 9), Box::new(locker.clone()), tune);
        assert_eq!(locker.ordinary(), 0, "{staging} staging slots");
        assert!(rig.store.ram_slots() < 8 * LAYERS);
        steps(&mut rig);
    }
}

/// A prompt's experts go into transit from ordinary memory too.
#[test]
fn transit_takes_an_expert_from_ordinary_memory() {
    let locker = CappedLocker::new(usize::MAX);
    let tune = |config: &mut ares_runtime::expert_store::StoreConfig| {
        recent_first(config);
        (config.transit_slots, config.staging_slots) = (vec![2], 4);
    };
    let whole = rig_locked(3, 8, (3, 9), Box::new(locker.clone()), tune).store.ram_bytes().0;
    locker.set_cap(whole as usize / 3);
    let mut rig = rig_locked(3, 8, (3, 9), Box::new(locker.clone()), tune);
    rig.store.device_mut(0).reaches(&locker);
    steps(&mut rig);
    rig.store.take_stats();
    for layer in 0..LAYERS {
        let wanted: Vec<u32> = (0..EXPERTS)
            .filter(|e| rig.store.in_ram(layer, *e) && !rig.store.in_vram(layer, *e))
            .collect();
        for pair in wanted.chunks(2) {
            rig.store.begin_step().unwrap();
            rig.store.transit_want(layer, pair).unwrap();
            rig.settle();
            let mut arrived = Vec::new();
            rig.store.transit_take(layer, &mut arrived);
            assert_eq!(arrived.len(), pair.len());
            let (pool, stride, _) = rig.store.transit_pool(layer).unwrap();
            for (expert, slot) in arrived {
                let bytes = rig.store.device(0).slot(pool, slot);
                assert_eq!(bytes[..stride as usize], expert_bytes(layer, expert)[..]);
            }
            rig.store.transit_release(layer, pair).unwrap();
            rig.store.end_step().unwrap();
            rig.settle();
        }
    }
    let stats = rig.store.take_stats();
    assert!(stats.staged_uploads > 0 && stats.transit_from_ram > stats.staged_uploads, "{stats:?}");
}
