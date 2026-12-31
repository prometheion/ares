//! The misses a device reads where they lie in RAM (#219, `expert_store/far.rs`): what the
//! store publishes in the tables of experts in RAM, what it holds in the RAM tier for them,
//! and when it withdraws them. On slots in ordinary memory (`HostSlots`), whose tables of
//! experts in RAM hold the host addresses a device would read.

mod expert_rig;

use std::time::{Duration, Instant};

use ares_cuda::{MAX_BATCH, RouteGroup};
use ares_io::Config;
use ares_runtime::expert_store::{FillOrder, FillPace};
use expert_rig::{EXPERTS, LAYERS, LENS, Rig, byte, recent_first, rig_in_ram, rig_in_ram_reading};

/// The groups of a decode step of one row that picks `experts`.
fn groups(experts: &[u32]) -> Vec<RouteGroup> {
    experts
        .iter()
        .map(|e| {
            let mut weight = [0.0; MAX_BATCH as usize];
            weight[0] = 1.0 / experts.len() as f32;
            RouteGroup { expert: *e, slot: None, rows: 1, weight }
        })
        .collect()
}

/// The groups of a decode step of `rows` rows that each pick all of `experts`.
fn groups_of_rows(experts: &[u32], rows: u32) -> Vec<RouteGroup> {
    experts
        .iter()
        .map(|e| {
            let mut weight = [0.0; MAX_BATCH as usize];
            weight[..rows as usize].fill(1.0 / experts.len() as f32);
            RouteGroup { expert: *e, slot: None, rows: (1 << rows) - 1, weight }
        })
        .collect()
}

/// Lets the store and the device work until nothing is on its way; false when that takes
/// longer than `limit` (the step would wait for ever).
fn settles_within(rig: &mut Rig, limit: Duration) -> bool {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        rig.store.poll().unwrap();
        rig.store.device_mut(0).run(usize::MAX);
        if rig.store.is_settled() {
            return true;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    false
}

/// The route record of every layer of a decode step that picks `experts`; returns the picks
/// that waited.
fn route(rig: &mut Rig, token: u32, experts: &[u32]) -> usize {
    (0..LAYERS)
        .map(|layer| rig.store.routed_rows(layer, token, 1, &groups(experts), &[]).unwrap())
        .sum()
}

/// The device reads `expert` of `layer` where it lies in RAM, and the record names its bytes.
fn assert_read_in_ram(rig: &Rig, layer: usize, expert: u32) {
    let record = rig
        .store
        .device(0)
        .far_record(layer, expert)
        .unwrap_or_else(|| panic!("layer {layer} expert {expert} is not published"));
    for (part, at) in [record.gate, record.up, record.down].into_iter().enumerate() {
        // SAFETY: the record names bytes of the store's RAM tier, which the rig keeps in
        // ordinary memory while the store lives.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, LENS[part]) };
        let want: Vec<u8> = (0..LENS[part]).map(|i| byte(layer, part, expert, i)).collect();
        assert_eq!(bytes, want, "layer {layer} expert {expert}, matrix {part}");
    }
    assert!(rig.store.is_published(layer, expert));
}

#[test]
fn a_miss_is_read_where_it_lies_in_ram_and_is_not_uploaded() {
    let mut rig = rig_in_ram(3, 4, None, |_| {});
    rig.store.begin_step().unwrap();
    // Only in the file: the kernels wait for the records, which come with the reads.
    assert_eq!(route(&mut rig, 1, &[3, 5]), 2 * LAYERS);
    rig.settle();
    for layer in 0..LAYERS {
        for expert in [3, 5] {
            assert_read_in_ram(&rig, layer, expert);
            assert_eq!(rig.store.device(0).entry(layer, expert), -1, "nothing was uploaded");
        }
    }
    rig.store.end_step().unwrap();
    rig.settle();
    // The next step reads them in place and waits for nothing.
    rig.store.begin_step().unwrap();
    assert_eq!(route(&mut rig, 2, &[3, 5]), 0);
    rig.store.end_step().unwrap();
    rig.settle();
    let stats = rig.store.take_stats();
    assert_eq!(stats.uploads, 0, "{stats:?}");
    assert_eq!(stats.far_reads, 4 * LAYERS as u64, "{stats:?}");
    // Every miss is counted where its bytes were: from the file once, then in RAM.
    let layers = LAYERS as u64;
    assert_eq!((stats.miss_from_disk, stats.miss_from_ram), (2 * layers, 2 * layers), "{stats:?}");
}

/// A pick that finds its expert published in RAM counts as a miss by where its bytes lie
/// (from RAM) and as a read in place (`far_reads`, the metric
/// `ares_expert_read_in_place_total`), with no upload and no wait.
#[test]
fn a_pick_of_a_published_expert_counts_as_a_miss_from_ram_and_a_read_in_place() {
    let mut rig = rig_in_ram(3, 4, None, |_| {});
    rig.store.begin_step().unwrap();
    route(&mut rig, 1, &[3, 5]);
    rig.settle();
    rig.store.end_step().unwrap();
    rig.settle();
    rig.store.take_stats();
    rig.store.begin_step().unwrap();
    assert_eq!(route(&mut rig, 2, &[3, 5]), 0, "published records need no wait");
    rig.store.end_step().unwrap();
    rig.settle();
    let stats = rig.store.take_stats();
    let layers = LAYERS as u64;
    assert_eq!((stats.picks, stats.hits), (2 * layers, 0), "{stats:?}");
    assert_eq!((stats.miss_from_ram, stats.far_reads), (2 * layers, 2 * layers), "{stats:?}");
    assert_eq!(stats.miss_from_disk + stats.miss_on_its_way, 0, "{stats:?}");
    assert_eq!(stats.uploads, 0, "{stats:?}");
}

#[test]
fn a_file_read_through_the_page_cache_leaves_its_experts_aligned_for_the_kernels() {
    // Such a file is read from any byte to any byte (a block of 1): the kernels' loads of 16
    // bytes need the matrices on boundaries of their own all the same (the mixture's tests on a
    // `tmpfs` ended with CUDA's "misaligned address").
    let reader = Config { direct: false, ..Config::default() };
    let mut rig = rig_in_ram_reading(3, 4, None, reader, |_| {});
    rig.store.begin_step().unwrap();
    route(&mut rig, 1, &[3, 5]);
    rig.settle();
    for layer in 0..LAYERS {
        for expert in [3, 5] {
            assert_read_in_ram(&rig, layer, expert);
            let record = rig.store.device(0).far_record(layer, expert).unwrap();
            for at in [record.gate, record.up, record.down] {
                assert_eq!(at % 16, 0, "layer {layer} expert {expert}: {record:?}");
            }
        }
    }
    rig.store.end_step().unwrap();
}

#[test]
fn the_rig_is_settled_only_once_the_device_has_the_records_a_poll_published() {
    // #296: a read that finished between the device's run and the last poll of a round of
    // `Rig::settle` had its record published by that poll; the store was settled, the device
    // had not run the record yet, and the test read no record. Polling alone, with the device
    // standing still, forces that order.
    let mut rig = rig_in_ram(3, 4, None, |_| {});
    rig.store.begin_step().unwrap();
    assert_eq!(route(&mut rig, 1, &[5]), LAYERS);
    let deadline = Instant::now() + Duration::from_secs(20);
    while !rig.store.is_settled() {
        assert!(Instant::now() < deadline, "the reads do not finish: {:?}", rig.store);
        rig.store.poll().unwrap();
        std::thread::sleep(Duration::from_micros(200));
    }
    let on_device = (0..LAYERS).all(|l| rig.store.device(0).far_record(l, 5).is_some());
    assert!(on_device || !rig.settled(), "settled with records the device has not run");
    rig.settle();
    for layer in 0..LAYERS {
        assert_read_in_ram(&rig, layer, 5);
    }
    rig.store.end_step().unwrap();
    rig.settle();
}

#[test]
fn published_experts_keep_their_slots_and_the_coldest_give_way_to_reads() {
    // Four RAM slots a layer; one of them is kept free of records between steps.
    let mut rig = rig_in_ram(3, 4, None, recent_first);
    for (token, picks) in [[0, 1], [2, 3]].iter().enumerate() {
        rig.store.begin_step().unwrap();
        route(&mut rig, token as u32, picks);
        rig.settle();
        rig.store.end_step().unwrap();
        rig.settle();
    }
    for layer in 0..LAYERS {
        for expert in 0..4 {
            assert_read_in_ram(&rig, layer, expert);
        }
    }
    // The tier is full of records: the step withdraws the coldest of each layer before it
    // begins, and a read takes its slot, not one a record names.
    rig.store.begin_step().unwrap();
    rig.store.device_mut(0).run(usize::MAX);
    for layer in 0..LAYERS {
        let withdrawn: Vec<u32> = (0..2).filter(|e| !rig.store.is_published(layer, *e)).collect();
        assert_eq!(withdrawn.len(), 1, "layer {layer}: the coldest of 0 and 1 gives way");
        assert!(rig.store.device(0).far_record(layer, withdrawn[0]).is_none());
    }
    assert_eq!(route(&mut rig, 3, &[6]), LAYERS);
    rig.settle();
    for layer in 0..LAYERS {
        let kept: Vec<u32> =
            (0..4).filter(|e| rig.store.is_published(layer, *e)).chain([6]).collect();
        assert_eq!(kept.len(), 4, "layer {layer}: {kept:?}");
        for expert in kept {
            assert_read_in_ram(&rig, layer, expert);
        }
    }
    rig.store.end_step().unwrap();
    rig.settle();
}

#[test]
fn the_tier_withdraws_every_record_before_it_gives_memory_back() {
    // Eight slots a layer in pieces of three.
    let mut rig = rig_in_ram(3, 8, Some((3, 8)), recent_first);
    let whole = rig.store.ram_bytes().0;
    for (token, picks) in [[0, 1], [2, 3], [4, 5], [6, 7]].iter().enumerate() {
        rig.store.begin_step().unwrap();
        route(&mut rig, token as u32, picks);
        rig.settle();
        rig.store.end_step().unwrap();
        rig.settle();
    }
    assert!((0..8).filter(|e| rig.store.is_published(0, *e)).count() >= 6);
    // Half of the memory goes: the experts that stay move out of the pieces that go, so no
    // record may name where they lay.
    rig.store.set_ram_target(whole / 2);
    assert!(rig.store.shrink_ram(Duration::ZERO).unwrap() > 0);
    drop(rig.store.take_released());
    rig.store.device_mut(0).run(usize::MAX);
    for layer in 0..LAYERS {
        for expert in 0..8 {
            assert!(!rig.store.is_published(layer, expert));
            assert!(rig.store.device(0).far_record(layer, expert).is_none());
        }
    }
    // The next step publishes what stayed, where it lies now.
    rig.store.begin_step().unwrap();
    rig.store.device_mut(0).run(usize::MAX);
    let mut published = 0;
    for layer in 0..LAYERS {
        for expert in (0..8).filter(|e| rig.store.is_published(layer, *e)) {
            assert_read_in_ram(&rig, layer, expert);
            published += 1;
        }
    }
    assert!(published >= LAYERS, "{published}");
    rig.store.end_step().unwrap();
    rig.settle();
}

/// Steps of one row that fill the RAM tier of every layer with experts `0..n` and publish them.
fn publish_first(rig: &mut Rig, n: u32) {
    for (token, first) in (0..n).step_by(2).enumerate() {
        rig.store.begin_step().unwrap();
        route(rig, token as u32, &[first, first + 1]);
        rig.settle();
        rig.store.end_step().unwrap();
        rig.settle();
    }
}

/// A step of `rows` rows that picks `experts` in every layer ends: each pick is read where it
/// lies in RAM or has a VRAM slot.
fn assert_step_ends(rig: &mut Rig, rows: u32, experts: &[u32]) {
    rig.store.begin_step().unwrap();
    rig.store.device_mut(0).run(usize::MAX);
    for layer in 0..LAYERS {
        rig.store
            .routed_rows(layer, 9, rows as usize, &groups_of_rows(experts, rows), &[])
            .unwrap();
    }
    assert!(
        settles_within(rig, Duration::from_secs(3)),
        "a pick of the step is never served: {:?}",
        rig.store
    );
    for layer in 0..LAYERS {
        for &expert in experts {
            let in_ram = rig.store.device(0).far_record(layer, expert).is_some();
            let in_vram = rig.store.device(0).entry(layer, expert) >= 0;
            assert!(in_ram || in_vram, "layer {layer} expert {expert}: neither in RAM nor VRAM");
        }
    }
    rig.store.end_step().unwrap();
    rig.settle();
}

#[test]
fn a_step_of_two_rows_that_misses_more_than_the_reserve_ends() {
    // Eight RAM slots a layer, a top 2: the reserve keeps 2 of them free of records. Two rows
    // pick three experts only in the file (review of #219: two were read, the third found no
    // slot that no record held, and the step waited for it until it failed).
    let mut rig = rig_in_ram(3, 8, None, recent_first);
    publish_first(&mut rig, 8);
    assert!((0..8).filter(|e| rig.store.is_published(0, *e)).count() >= 5);
    assert_step_ends(&mut rig, 2, &[8, 9, 10]);
    let stats = rig.store.take_stats();
    assert!(stats.far_withdrawn_in_step >= LAYERS as u64, "{stats:?}");
    // Each was read where it lies, as the layer had room after the coldest records gave way.
    for layer in 0..LAYERS {
        for expert in [8, 9, 10] {
            assert_read_in_ram(&rig, layer, expert);
        }
    }
}

#[test]
fn a_layer_of_few_ram_slots_uploads_what_its_records_cannot_hold() {
    // Four RAM slots a layer, every one of them picked in a step of two rows that also picks
    // two experts of the file: no record may give way, three slots at most hold records, and
    // the rest goes into VRAM.
    let mut rig = rig_in_ram(3, 4, None, recent_first);
    publish_first(&mut rig, 4);
    assert_step_ends(&mut rig, 2, &[0, 1, 2, 3, 8, 9]);
    let stats = rig.store.take_stats();
    assert!(stats.uploads > 0, "{stats:?}");
}

/// Which layers of the running step are complete.
fn complete(rig: &Rig) -> Vec<bool> {
    (0..LAYERS).map(|layer| rig.store.is_complete(layer)).collect()
}

/// Fills the first `count` experts of every layer into VRAM.
fn fill_first(rig: &mut Rig, count: u32) {
    let first: Vec<(usize, Vec<u32>)> =
        (0..LAYERS).map(|layer| (layer, (0..count).collect())).collect();
    let mut fill = rig.store.plan_listed_fill(&first, FillOrder::File);
    while !fill.is_done() {
        rig.store.advance_fill(&mut fill, FillPace::START).unwrap();
        rig.quiet();
    }
}

#[test]
fn a_fill_brings_every_expert_through_ram_slots_that_steps_filled_with_records() {
    // Four RAM slots a layer, and a VRAM slot for every expert. The first steps teach no heat, as
    // a load's first steps do, so nothing is promoted: their picks stay in RAM, a record names
    // each, and no slot is left for the reads of the fill that comes before the next step.
    let mut rig = rig_in_ram(u64::from(EXPERTS), 4, None, |config| config.vram_reserve = 0);
    rig.store.learn(false);
    publish_first(&mut rig, 4);
    rig.store.learn(true);
    assert!((0..LAYERS).all(|layer| (0..4).all(|e| rig.store.is_published(layer, e))));
    fill_first(&mut rig, EXPERTS);
    for layer in 0..LAYERS {
        assert_eq!(rig.store.held(layer).0, EXPERTS as usize, "layer {layer}: in VRAM");
    }
    // The next step finds each in VRAM, and no record stays of one that is there.
    rig.store.begin_step().unwrap();
    assert_eq!(route(&mut rig, 9, &[0, 3, EXPERTS - 1]), 0);
    rig.settle();
    for layer in 0..LAYERS {
        assert!((0..EXPERTS).all(|e| !rig.store.is_published(layer, e)), "layer {layer}");
        rig.assert_usable(layer, EXPERTS - 1);
    }
    rig.store.end_step().unwrap();
}

/// Steps without picks until every layer is complete: that step is running then.
fn begin_complete(rig: &mut Rig) {
    for _ in 0..20 {
        rig.store.begin_step().unwrap();
        rig.settle();
        if complete(rig) == [true; LAYERS] {
            return;
        }
        rig.store.end_step().unwrap();
        rig.settle();
    }
    panic!("layers stay incomplete: {:?}", rig.store);
}

#[test]
fn a_layer_with_every_expert_in_a_tier_is_complete_and_its_records_miss_nothing() {
    // Two experts of a layer in VRAM and a place for every one in RAM: the others leave the two
    // slots free that the reserve keeps.
    let mut rig = rig_in_ram(3, u64::from(EXPERTS), None, recent_first);
    fill_first(&mut rig, 2);
    rig.store.take_stats();
    rig.store.begin_step().unwrap();
    rig.store.end_step().unwrap();
    assert_eq!(rig.store.take_stats().guess_reads, 0, "nobody asked for complete layers");
    // Asked for, the first step finds none and has what no tier holds read behind its own reads.
    rig.store.watch_complete_layers(true);
    rig.store.begin_step().unwrap();
    assert_eq!(complete(&rig), [false; LAYERS]);
    assert!(!rig.store.run_ahead(0), "a layer that may need the host is not run ahead at");
    rig.settle();
    rig.store.end_step().unwrap();
    rig.settle();
    begin_complete(&mut rig);
    // Before any record of the step arrives the device has every expert.
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            let in_vram = rig.store.device(0).entry(layer, expert) >= 0;
            assert!(in_vram || rig.store.device(0).far_record(layer, expert).is_some());
        }
    }
    rig.store.take_stats();
    for (token, picks) in [[0, 1], [6, 7], [3, 9]].iter().enumerate() {
        assert!((0..LAYERS).all(|layer| rig.store.run_ahead(layer)), "{token}");
        assert_eq!(route(&mut rig, token as u32, picks), 0);
        rig.settle();
        rig.store.end_step().unwrap();
        assert!(!rig.store.is_complete(0), "only in a step");
        rig.settle();
        rig.store.begin_step().unwrap();
    }
    let stats = rig.store.take_stats();
    assert_eq!((stats.uploads, stats.miss_from_disk), (0, 0), "{stats:?}");
}

#[test]
fn a_layer_whose_tiers_lack_the_room_for_all_experts_is_not_read_full() {
    let mut rig = rig_in_ram(3, 4, None, recent_first);
    rig.store.watch_complete_layers(true);
    for token in 0..3 {
        rig.store.begin_step().unwrap();
        assert_eq!(complete(&rig), [false; LAYERS]);
        route(&mut rig, token, &[0, 1]);
        rig.settle();
        rig.store.end_step().unwrap();
        rig.settle();
    }
    let stats = rig.store.take_stats();
    assert_eq!(stats.guess_reads, 0, "{stats:?}");
}

/// The kernels of a layer enqueued ahead have run without what its record finds in no tier: the
/// step must end with an error. Nothing the engine does brings that about, so the test does: in
/// the same step it has the layer bring experts into VRAM, whose members are then on their way
/// down to RAM.
#[test]
fn a_pick_in_no_tier_ends_a_step_that_ran_ahead_at_its_layer() {
    for ahead in [false, true] {
        let mut rig = rig_in_ram(3, u64::from(EXPERTS), None, recent_first);
        fill_first(&mut rig, 2);
        rig.store.watch_complete_layers(true);
        begin_complete(&mut rig);
        let before: Vec<u32> = (0..EXPERTS).filter(|e| rig.store.in_vram(0, *e)).collect();
        if ahead {
            assert!(rig.store.run_ahead(0));
        }
        let others: Vec<u32> = (0..EXPERTS).filter(|e| !before.contains(e)).take(3).collect();
        rig.store.routed(0, &others).unwrap();
        let gone = before
            .into_iter()
            .find(|e| !rig.store.in_vram(0, *e) && !rig.store.is_published(0, *e));
        let gone = gone.expect("a member that left VRAM in the step");
        let result = rig.store.routed_rows(0, 0, 1, &groups(&[gone]), &[]);
        assert_eq!(result.is_err(), ahead, "{result:?}");
        if let Err(error) = result {
            assert!(error.to_string().contains("ahead of the host"), "{error}");
        }
    }
}

/// The balance between the layers takes slots from a layer that few experts serve, but not those
/// without which the layer's tiers no longer hold all of its experts: it would never be complete
/// again, and no step a graph (the first AMD card's layers had five slots to spare, #514).
#[test]
fn the_balance_leaves_a_layer_the_room_for_all_of_its_experts() {
    for watch in [false, true] {
        // Six slots in VRAM and the others' in RAM, with two more that the reserve keeps: just
        // the room.
        let mut rig = rig_in_ram(6, u64::from(EXPERTS) - 4, None, |config| {
            config.vram_reserve = 0;
            config.rebalance_every = 1;
        });
        fill_first(&mut rig, 6);
        rig.store.watch_complete_layers(watch);
        let mut last = [false; LAYERS];
        for step in 0..60u32 {
            rig.store.begin_step().unwrap();
            last = std::array::from_fn(|layer| rig.store.run_ahead(layer));
            // The reads for the layers' sake start before a route record drops them.
            rig.settle();
            for layer in 0..LAYERS {
                // The first layer picks the same two experts, the others all of theirs in turn.
                let at = if layer == 0 { 0 } else { step * 2 % EXPERTS };
                rig.store.routed_rows(layer, step, 1, &groups(&[at, at + 1]), &[]).unwrap();
                rig.settle();
            }
            rig.store.end_step().unwrap();
            rig.settle();
        }
        let slots = rig.store.slots(0).0;
        eprintln!("watch {watch}: layer 0 has {slots} slots in VRAM, complete {last:?}");
        assert_eq!(slots == 6, watch, "{slots} slots");
        assert_eq!(last, [watch; LAYERS]);
    }
}
