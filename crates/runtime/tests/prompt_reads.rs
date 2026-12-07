//! What reading two prompts at once costs the expert store, counted on the store of the
//! expert rig (a small model file, slots in ordinary memory): the experts a mixture of
//! experts brings from the file and over the link when two long prompts are read in pieces
//! of the own rows turn about, in turn as one pass each (a pass runs a layer's experts once
//! for all its rows), or together in one pass. This decides how the conductor reads
//! prompts that wait together on a model that reads a prompt layer by layer (#165).

use ares_runtime::expert_store::StoreStats;

mod expert_rig;

use expert_rig::*;

/// The rows of each prompt, and of a piece of the own rows.
const ROWS: usize = 512;
const PIECE: usize = 32;
/// The experts a row picks.
const TOP_K: usize = 2;

/// A store whose tiers hold a quarter of a layer's experts each, so that most of what a
/// long prompt picks is in neither (Flash-Next with most experts off the card), and whose
/// wide steps bring their misses through transit.
fn store() -> Rig {
    rig(4, 4, |config| {
        config.transit_slots = vec![4];
        config.staging_slots = 4;
        recent_first(config);
    })
}

/// A small generator of numbers, so that the picks are the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The picks of `ROWS` rows of a prompt in every layer: each row picks `TOP_K` experts, the
/// prompt's favourites more often (a text of its own routes to experts of its own), as
/// `picks[row][layer]`.
fn prompt(seed: u64) -> Vec<Vec<Vec<u32>>> {
    let mut rng = Rng(seed);
    let favourites: Vec<Vec<u32>> = (0..LAYERS)
        .map(|_| (0..6).map(|_| (rng.next() % u64::from(EXPERTS)) as u32).collect())
        .collect();
    (0..ROWS)
        .map(|_| {
            (0..LAYERS)
                .map(|layer| {
                    let mut row: Vec<u32> = Vec::new();
                    while row.len() < TOP_K {
                        let n = rng.next();
                        let expert = if n.is_multiple_of(3) {
                            (n / 3 % u64::from(EXPERTS)) as u32
                        } else {
                            favourites[layer][(n / 3 % 6) as usize]
                        };
                        if !row.contains(&expert) {
                            row.push(expert);
                        }
                    }
                    row
                })
                .collect()
        })
        .collect()
}

/// One step whose rows are `rows`, as a wide step runs it: in every layer the experts the
/// rows pick that have no VRAM slot come through transit, a round at a time, and the heat
/// learns what the rows picked.
fn step(rig: &mut Rig, rows: &[&[Vec<u32>]]) {
    rig.store.begin_step().unwrap();
    for layer in 0..LAYERS {
        let mut counts = [0u32; EXPERTS as usize];
        for row in rows {
            for expert in &row[layer] {
                counts[*expert as usize] += 1;
            }
        }
        rig.store.record_counts(layer, &counts, 1.0);
        let missing: Vec<u32> = (0..EXPERTS)
            .filter(|&e| counts[e as usize] > 0 && !rig.store.in_vram(layer, e))
            .collect();
        if !missing.is_empty() {
            rig.store.transit_want(layer, &missing).unwrap();
        }
        let mut done = 0;
        while done < missing.len() {
            rig.settle();
            let mut arrived = Vec::new();
            rig.store.transit_take(layer, &mut arrived);
            let experts: Vec<u32> = arrived.iter().map(|(expert, _)| *expert).collect();
            done += experts.len();
            rig.store.transit_release(layer, &experts).unwrap();
        }
    }
    rig.store.end_step().unwrap();
    rig.settle();
}

/// The experts brought from the file and over the link.
fn brought(stats: &StoreStats) -> (u64, u64) {
    (stats.transit_reads + stats.demand_reads, stats.transit_uploads + stats.uploads)
}

/// Reads the two prompts as `order` says, from a store that a prompt read before has warmed,
/// and returns what was brought.
fn read(order: impl FnOnce(&mut Rig, &[Vec<Vec<u32>>], &[Vec<Vec<u32>>])) -> (u64, u64) {
    let (a, b, warm) = (prompt(1), prompt(2), prompt(3));
    let mut rig = store();
    step(&mut rig, &warm.iter().map(Vec::as_slice).collect::<Vec<_>>());
    rig.store.take_stats();
    order(&mut rig, &a, &b);
    brought(&rig.store.take_stats())
}

fn all(rows: &[Vec<Vec<u32>>]) -> Vec<&[Vec<u32>]> {
    rows.iter().map(Vec::as_slice).collect()
}

#[test]
fn two_prompts_read_in_turn_bring_a_fraction_of_what_their_pieces_bring() {
    // Pieces of the own rows, one of each prompt in turn (what the conductor did for a
    // prompt that came beside a paused pass, #165).
    let pieces = read(|rig, a, b| {
        for (x, y) in a.chunks(PIECE).zip(b.chunks(PIECE)) {
            step(rig, &all(x));
            step(rig, &all(y));
        }
    });
    // One pass each, one after the other.
    let in_turn = read(|rig, a, b| {
        step(rig, &all(a));
        step(rig, &all(b));
    });
    // One pass of both.
    let together = read(|rig, a, b| {
        let mut rows = all(a);
        rows.extend(all(b));
        step(rig, &rows);
    });
    eprintln!(
        "brought (file, link): pieces {pieces:?}, in turn {in_turn:?}, together {together:?}"
    );
    // A pass brings each expert of a layer once for all its rows; pieces bring them again
    // for every piece.
    let pieces_per_prompt = (ROWS / PIECE) as u64;
    assert!(in_turn.1 * pieces_per_prompt / 2 < pieces.1, "{pieces:?} against {in_turn:?}");
    assert!(in_turn.0 * pieces_per_prompt / 2 < pieces.0, "{pieces:?} against {in_turn:?}");
    // Together saves at most what one of the two passes brings.
    assert!(together.1 <= in_turn.1 && in_turn.1 <= 2 * together.1, "{in_turn:?} {together:?}");
    assert!(together.0 <= in_turn.0 && in_turn.0 <= 2 * together.0, "{in_turn:?} {together:?}");
}
