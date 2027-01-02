//! Tests of filling the tiers from the heat (`expert_store/fill.rs`) on a
//! small model file and slots in ordinary memory (`HostSlots`), whose copies
//! run only when the test says so, as in `tests/expert_store.rs`.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use ares_io::Config;
use ares_runtime::expert_store::{FillOrder, FillPace, FillTier, TierFill};

mod expert_rig;

use expert_rig::*;

/// A store with `vram_slots` slots per layer in VRAM (one of them kept free
/// between steps) and `ram_slots` in RAM, the RAM tier in pieces of
/// `pieces.0` slots of which `pieces.1` are locked at the start.
fn rig(vram_slots: u64, ram_slots: u64, pieces: Option<(usize, usize)>) -> Rig {
    rig_reading(vram_slots, ram_slots, pieces, Config::default(), |_| {})
}

impl Rig {
    /// Gives `layer` the heat `heat[e]` for the experts named, none for the
    /// others.
    fn heat(&mut self, layer: usize, heat: &[(u32, f32)]) {
        let mut values = vec![0.0; EXPERTS as usize];
        for (expert, h) in heat {
            values[*expert as usize] = *h;
        }
        self.store.set_heat(layer, &values);
    }

    /// Runs a fill to its end.
    fn fill(&mut self, fill: &mut TierFill, pace: FillPace) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !(fill.is_done() && self.store.is_quiet()) {
            self.store.advance_fill(fill, pace).unwrap();
            self.store.device_mut(0).run(usize::MAX);
            assert!(Instant::now() < deadline, "the fill does not end: {fill:?}");
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// What VRAM and RAM hold of `layer`.
    fn held(&self, layer: usize) -> (BTreeSet<u32>, BTreeSet<u32>) {
        let vram = (0..EXPERTS).filter(|e| self.store.in_vram(layer, *e)).collect();
        let ram = (0..EXPERTS).filter(|e| self.store.in_ram(layer, *e)).collect();
        (vram, ram)
    }

    /// Every (layer, expert) that a tier holds.
    fn everything(&self) -> BTreeSet<(usize, u32)> {
        (0..LAYERS)
            .flat_map(|l| (0..EXPERTS).map(move |e| (l, e)))
            .filter(|(l, e)| self.store.in_vram(*l, *e) || self.store.in_ram(*l, *e))
            .collect()
    }
}

/// A copy of the model on another drive is made in this order (#542).
#[test]
fn the_experts_no_tier_holds_are_copied_first_the_hottest_before_the_others() {
    let mut rig = rig(3, 2, None);
    rig.heat(0, &[(1, 9.0), (2, 5.0)]);
    rig.heat(1, &[(0, 7.0)]);
    let mut fill = rig.store.plan_listed_fill(&[(0, vec![1])], FillOrder::File);
    rig.fill(&mut fill, FillPace::START);
    assert!(rig.store.holds(0, 1));
    let order = rig.store.drive_order();
    let model = ares_gguf::Gguf::open(&rig.store.reader().files()[0].path).unwrap();
    let names = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
    let map = ares_io::ExpertMap::discover(&model, &names).unwrap();
    let experts = || (0..LAYERS).flat_map(|l| (0..EXPERTS).map(move |e| (l, e)));
    let place = |layer: usize, expert: u32| {
        let first = map.ranges(layer, expert as usize).unwrap().next().unwrap();
        order.iter().position(|range| *range == first).expect("every expert is in the order")
    };
    let mut sorted: Vec<(usize, u32)> = experts().collect();
    sorted.sort_by_key(|(l, e)| place(*l, *e));
    assert_eq!(sorted[..2], [(1, 0), (0, 2)], "by heat, whatever the layer");
    assert_eq!(*sorted.last().unwrap(), (0, 1), "what a tier holds comes last, hot as it is");
}

fn set(experts: &[u32]) -> BTreeSet<u32> {
    experts.iter().copied().collect()
}

const ALL: [usize; LAYERS] = [0, 1, 2];

#[test]
fn a_fill_brings_the_hottest_into_vram_and_the_next_into_ram() {
    // Four VRAM slots a layer, one of them kept free; four RAM slots.
    let mut rig = rig(4, 4, None);
    rig.heat(
        0,
        &[(5, 9.0), (7, 8.0), (2, 7.0), (11, 6.0), (0, 5.0), (14, 4.0), (3, 3.0), (9, 2.5)],
    );
    rig.heat(1, &[(1, 1.0), (2, 0.5)]);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::File);
    rig.fill(&mut fill, FillPace::START);

    let (vram, ram) = rig.held(0);
    assert_eq!(vram, set(&[2, 5, 7]), "the three hottest take the free slots but one");
    // RAM keeps the next four: the copies of those VRAM took on their way up
    // are worth nothing there and gave way.
    let outside: BTreeSet<u32> = ram.difference(&vram).copied().collect();
    assert_eq!(outside, set(&[0, 3, 11, 14]));
    assert!(!rig.store.in_ram(0, 9) && !rig.store.in_vram(0, 9), "no room was left for it");
    for expert in [2, 5, 7] {
        rig.assert_usable(0, expert);
    }
    // A layer with two experts of any heat brings two, one without brings
    // nothing.
    assert_eq!(rig.held(1).0, set(&[1, 2]));
    assert!(rig.held(2).0.is_empty() && rig.held(2).1.is_empty());
    let stats = fill.stats();
    assert_eq!((stats.vram, stats.ram, stats.reads, stats.dropped), (5, 4, 9, 0));
    assert_eq!(stats.read_bytes, rig.store.stats().demand_read_bytes);
}

#[test]
fn the_start_reads_in_the_order_of_the_file_and_the_idle_fill_the_hottest_first() {
    let mut rig = rig(4, 4, None);
    rig.heat(0, &[(9, 1.0), (3, 2.0), (12, 3.0), (6, 9.0), (1, 0.5)]);
    rig.heat(2, &[(4, 4.0), (8, 0.7)]);
    rig.heat(1, &[(15, 6.0)]);

    // At the start: layer by layer, in each those for VRAM, then those for
    // RAM, each in the order of the layer's tensors.
    let file = rig.store.plan_fill(&ALL, FillOrder::File).todo();
    let order: Vec<(usize, u32)> = file.iter().map(|(l, e, _)| (*l, *e)).collect();
    assert_eq!(order, [(0, 3), (0, 6), (0, 12), (0, 1), (0, 9), (1, 15), (2, 4), (2, 8)]);
    let to_vram: BTreeSet<(usize, u32)> =
        file.iter().filter(|i| i.2 == FillTier::Vram).map(|(l, e, _)| (*l, *e)).collect();
    assert_eq!(to_vram, [(0, 6), (0, 12), (0, 3), (1, 15), (2, 4), (2, 8)].into());

    // Idle: those meant for VRAM, the hottest first over all layers, then
    // those meant for RAM.
    let idle = rig.store.plan_fill(&ALL, FillOrder::Heat).todo();
    let order: Vec<(usize, u32)> = idle.iter().map(|(l, e, _)| (*l, *e)).collect();
    assert_eq!(order, [(0, 6), (1, 15), (2, 4), (0, 12), (0, 3), (2, 8), (0, 9), (0, 1)]);

    // The experts come in that order: one read at a time, each arrives
    // before the next is started.
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::File);
    let one = FillPace { reads: 1, uploads: 1, demand: true };
    let mut arrived = Vec::new();
    while !fill.is_done() {
        let before = rig.everything();
        rig.store.advance_fill(&mut fill, one).unwrap();
        rig.quiet();
        arrived.extend(rig.everything().difference(&before).copied());
    }
    assert_eq!(arrived, [(0, 3), (0, 6), (0, 12), (0, 1), (0, 9), (1, 15), (2, 4), (2, 8)]);
}

#[test]
fn what_goes_up_passes_through_ram_before_what_stays_there_takes_its_slots() {
    // Six VRAM slots (one kept free) and two RAM slots a layer: five experts
    // go up through the two RAM slots, two stay there. In the order of their
    // numbers those that stay would take both RAM slots before the last two
    // that go up had passed.
    let mut rig = rig(6, 2, None);
    rig.heat(0, &[(0, 1.0), (1, 10.0), (2, 9.0), (3, 8.0), (4, 2.0), (5, 7.0), (6, 6.0)]);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::File);
    rig.fill(&mut fill, FillPace::START);
    assert_eq!(rig.held(0), (set(&[1, 2, 3, 5, 6]), set(&[0, 4])));
    let stats = fill.stats();
    assert_eq!((stats.vram, stats.ram, stats.reads, stats.dropped), (5, 2, 7, 0));
}

/// An expert read into RAM for VRAM waits there for its upload while the device is busy. The
/// reads behind it must not take its RAM slot meanwhile: with two RAM slots a layer and one
/// upload at a time, the fill dropped every second expert of the layer it listed whole
/// (a small model's tier of experts since #292: one missed expert of 48 in its last layer).
#[test]
fn an_expert_that_waits_for_its_upload_keeps_its_ram_slot() {
    let mut rig = rig(8, 2, None);
    let all: Vec<u32> = (0..7).collect();
    let mut fill = rig.store.plan_listed_fill(&[(0, all.clone())], FillOrder::File);
    let pace = FillPace { reads: 4, uploads: 1, demand: true };
    let deadline = Instant::now() + Duration::from_secs(20);
    while !(fill.is_done() && rig.store.is_quiet()) {
        rig.store.advance_fill(&mut fill, pace).unwrap();
        // The device copies one thing at a time, slower than the reads come in.
        rig.store.device_mut(0).run(1);
        assert!(Instant::now() < deadline, "the fill does not end: {fill:?}");
        std::thread::sleep(Duration::from_micros(300));
    }
    assert_eq!(rig.held(0).0, set(&all), "{:?}", fill.stats());
    assert_eq!(fill.stats().dropped, 0, "{:?}", fill.stats());
}

#[test]
fn a_listed_fill_says_which_layers_lists_and_reads_it_still_waits_for() {
    let mut rig = rig(8, 8, None);
    let mut fill =
        rig.store.plan_listed_fill(&[(0, (0..4).collect()), (2, vec![1, 2])], FillOrder::File);
    assert_eq!(fill.waiting(), [(0, 4, 0, 0), (2, 2, 0, 0)]);
    let one = FillPace { reads: 1, uploads: 1, demand: true };
    rig.store.advance_fill(&mut fill, one).unwrap();
    let waiting = fill.waiting();
    assert_eq!(waiting.iter().map(|(_, lists, _, _)| *lists).sum::<usize>(), fill.todo().len());
    assert!(waiting.iter().any(|(layer, lists, _, _)| *layer == 0 && *lists < 4), "{waiting:?}");
    let (reads, _, _) = rig.store.on_its_way();
    assert_eq!(reads, [0], "one read of layer 0 is on its way");
}

#[test]
fn a_step_stops_the_idle_fill_at_once() {
    let mut rig = rig(4, 4, None);
    rig.heat(0, &[(1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0), (5, 1.0)]);
    rig.heat(1, &[(6, 5.0), (7, 4.0), (8, 3.0)]);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    let planned = fill.left();
    rig.store.advance_fill(&mut fill, FillPace::IDLE).unwrap();
    // Two experts are on their way from the file, as prefetches.
    assert_eq!(fill.stats().reads, FillPace::IDLE.reads as u64);
    assert_eq!(rig.store.stats().guess_reads, 2);
    // The hottest of each of the first two layers: the order is the heat's.
    assert_eq!(fill.todo()[0], (0, 2, FillTier::Vram));

    // A request comes: its step begins and the fill does nothing more.
    rig.store.begin_step().unwrap();
    for _ in 0..5 {
        rig.store.advance_fill(&mut fill, FillPace::IDLE).unwrap();
        rig.store.device_mut(0).run(usize::MAX);
    }
    assert_eq!(fill.stats().reads, 2, "no read is started while a step runs");
    assert_eq!(fill.left(), planned, "and nothing else of the fill moves");
    // The step's own miss is read and comes into its slot.
    assert_eq!(rig.store.routed(2, &[13]).unwrap(), 1);
    rig.quiet();
    rig.assert_usable(2, 13);
    rig.store.end_step().unwrap();
    rig.quiet();
    let stats = rig.store.take_stats();
    assert_eq!((stats.demand_reads, stats.guess_reads), (1, 2));
    // What was on its way arrived and took its slot in RAM; nothing went up.
    assert!(rig.store.in_ram(0, 1) && rig.store.in_ram(1, 6));
    assert!(!rig.store.in_vram(0, 1) && !rig.store.in_vram(1, 6));
    assert_eq!(rig.everything().len(), 3);

    // Idle again: a new plan goes on from what is there.
    drop(fill);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    rig.fill(&mut fill, FillPace::IDLE);
    assert_eq!(rig.held(0).0, set(&[1, 2, 3]));
    assert_eq!(rig.held(1).0, set(&[6, 7, 8]));
    // The first two came up from RAM without a read.
    assert_eq!(fill.stats().reads, 6);
}

#[test]
fn a_fill_makes_vram_the_hottest_and_evicts_nothing_worth_something_from_ram() {
    // Three VRAM slots a layer, one kept free: two experts go up. Three RAM
    // slots.
    let mut rig = rig(3, 3, None);
    rig.heat(0, &[(1, 9.0), (2, 8.0), (3, 7.0), (4, 6.0), (5, 5.0)]);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::File);
    rig.fill(&mut fill, FillPace::START);
    assert_eq!(rig.held(0), (set(&[1, 2]), set(&[3, 4, 5])));

    // Hotter experts that RAM has no room for, while its members are worth
    // something: nothing is planned for RAM, and nothing can pass through it.
    rig.heat(0, &[(1, 9.0), (2, 8.0), (3, 7.0), (4, 6.0), (5, 5.0), (10, 50.0), (11, 40.0)]);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    assert_eq!(fill.todo(), [(0, 10, FillTier::Vram), (0, 11, FillTier::Vram)]);
    rig.fill(&mut fill, FillPace::IDLE);
    assert_eq!(rig.held(0), (set(&[1, 2]), set(&[3, 4, 5])));
    assert_eq!(fill.stats().dropped, 2, "{:?}", fill.stats());

    // Members of RAM without heat are room. The hottest outsider takes the
    // VRAM slot of the colder member, which goes down to RAM; the member that
    // is hotter than every outsider stays, and the next outsider goes to RAM.
    rig.heat(0, &[(1, 90.0), (2, 8.0), (3, 7.0), (10, 50.0), (11, 40.0)]);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    assert_eq!(fill.todo(), [(0, 10, FillTier::Vram), (0, 11, FillTier::Ram)]);
    rig.fill(&mut fill, FillPace::IDLE);
    // The first took the slot kept free; the end of the next step frees one
    // again, the coldest.
    rig.store.begin_step().unwrap();
    rig.store.end_step().unwrap();
    rig.quiet();
    let (vram, ram) = rig.held(0);
    assert_eq!(vram, set(&[1, 10]), "the hottest two");
    assert!(ram.contains(&2) && ram.contains(&11) && ram.contains(&3), "{ram:?}");
    assert_eq!(rig.store.device(0).entry(0, 2), -1, "the cold member left the table");
    rig.assert_usable(0, 1);
    rig.assert_usable(0, 10);
}

#[test]
fn the_fill_follows_the_ram_tier_and_never_fights_a_shrink() {
    // Four RAM slots a layer in pieces of two slots, all locked at the start;
    // three VRAM slots, one kept free.
    let mut rig = rig(3, 4, Some((2, 6)));
    for layer in ALL {
        let heat: Vec<(u32, f32)> = (0..EXPERTS).map(|e| (e, 1.0 + e as f32)).collect();
        rig.heat(layer, &heat);
    }
    let (locked, _) = rig.store.ram_bytes();
    let piece = locked / 6;

    // The tier is to give two pieces back: while it holds more than it may,
    // nothing is read into it, and so nothing goes up through it either.
    rig.store.set_ram_target(locked - 2 * piece);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    for _ in 0..5 {
        rig.store.advance_fill(&mut fill, FillPace::IDLE).unwrap();
        rig.store.device_mut(0).run(usize::MAX);
    }
    assert_eq!(fill.stats().reads, 0, "no read while the tier shrinks");
    assert_eq!(rig.store.shrink_ram(Duration::from_secs(1)).unwrap(), 2);
    drop(rig.store.take_released());
    assert_eq!(rig.store.ram_slots(), 8);

    // What is left is filled, no more.
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    rig.fill(&mut fill, FillPace::IDLE);
    let held_ram: usize = ALL.iter().map(|l| rig.store.held(*l).1).sum();
    assert_eq!(held_ram, 8, "every slot the tier holds now, and not one more");
    for layer in ALL {
        let (vram, _) = rig.held(layer);
        assert_eq!(vram, set(&[14, 15]), "layer {layer}: the hottest in its free VRAM slots");
    }

    // The tier may hold all again: the pieces come back empty and the next
    // fill takes them.
    rig.store.set_ram_target(locked);
    assert_eq!(rig.store.grow_ram(10).unwrap(), 2);
    assert_eq!(rig.store.ram_slots(), 12);
    let mut fill = rig.store.plan_fill(&ALL, FillOrder::Heat);
    assert_eq!(fill.todo().len(), 4);
    rig.fill(&mut fill, FillPace::IDLE);
    let held_ram: usize = ALL.iter().map(|l| rig.store.held(*l).1).sum();
    assert_eq!(held_ram, 12);
    // What RAM held stays: the hottest outside VRAM.
    for layer in ALL {
        let (_, ram) = rig.held(layer);
        assert!(ram.contains(&13), "layer {layer}: {ram:?}");
    }
}
