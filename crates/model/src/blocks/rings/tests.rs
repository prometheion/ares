//! A model of the memory of the rings: entries hold the names of the cells in them, and every
//! row of every step reads its window back in the form the rule gives each tile.

use super::*;

const FORMATS: [CacheFormat; 6] = [
    CacheFormat::F16,
    CacheFormat::Q8,
    CacheFormat::Q7,
    CacheFormat::Q6,
    CacheFormat::Q5,
    CacheFormat::Q4,
];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(n.max(1))) as u32
    }
}

/// The name of a cell: 0 for one that was never written, else its sequence and position. A cell
/// of a rejected draft has a name of its own.
type Cell = u64;

type Tile = Vec<Cell>;

fn cell(text: u32, pos: u32) -> Cell {
    (u64::from(text) + 1) << 32 | u64::from(pos)
}

const REJECTED: Cell = 1 << 63;

/// The entries of one layer.
struct Memory {
    rings: Rings,
    exact: Vec<Tile>,
    converted: Vec<Tile>,
    conversions: usize,
    moves: usize,
}

/// A slot's part of the pools: what a checkpoint copies.
type Saved = (Vec<Tile>, Vec<Tile>);

impl Memory {
    fn new(shape: RingShape, slots: u32) -> Self {
        let rings = Rings::new(shape, slots);
        let empty = |n: u32| vec![vec![0; TILE as usize]; n as usize];
        Self {
            exact: empty(rings.exact_entries()),
            converted: empty(slots * shape.converted()),
            rings,
            conversions: 0,
            moves: 0,
        }
    }

    fn run(&mut self, work: Work) {
        // The conversions run at once on a device, and so do the moves: none may read what
        // another writes.
        let mut pages: Vec<u32> = work.convert.iter().map(|c| c.page).collect();
        pages.sort_unstable();
        pages.dedup();
        assert_eq!(pages.len(), work.convert.len(), "a converted entry is written twice");
        for c in &work.convert {
            self.converted[c.page as usize] = self.exact[c.exact as usize].clone();
        }
        for m in &work.moves {
            assert!(!work.moves.iter().any(|other| other.to == m.from), "a move from a target");
            self.exact[m.to as usize] = self.exact[m.from as usize].clone();
        }
        self.conversions += work.convert.len();
        self.moves += work.moves.len();
    }

    /// A step of `rows` rows of each reach: its cells are written, then every row reads.
    /// `text` names the slot's sequence, the rows from `wrong` on are rejected drafts.
    fn step(&mut self, reaches: &[(Reach, u32, u32)]) {
        let of: Vec<Reach> = reaches.iter().map(|r| r.0).collect();
        let work = self.rings.prepare(&of).unwrap();
        self.run(work);
        for (r, text, wrong) in reaches {
            for row in 0..r.rows {
                let pos = r.pos0 + row;
                let name = cell(*text, pos) | if row >= *wrong { REJECTED } else { 0 };
                let at = (pos % TILE) as usize;
                match self.rings.place(r.slot, pos / TILE) {
                    Place::Exact(e) => self.exact[e as usize][at] = name,
                    Place::Converted(c) => {
                        assert!(self.rings.shape.newest.is_none(), "a row writes a converted tile");
                        self.converted[c as usize][at] = name;
                    }
                }
            }
        }
        for (r, text, wrong) in reaches {
            // The rows of a prompt read one table; those of a window differ.
            let some = [0, r.rows / 2, r.rows - 1];
            for row in (0..r.rows).filter(|row| !r.settles || some.contains(row)) {
                self.read(r, *text, *wrong, row);
            }
        }
    }

    fn read(&self, r: &Reach, text: u32, wrong: u32, row: u32) {
        let (pos, window) = (r.pos0 + row, self.rings.shape.window);
        // The position whose rule the row reads by: a prompt's rows read together.
        let rule = if r.settles { r.pos0 } else { pos };
        let ahead = self.rings.ahead(r.slot).filter(|a| pos >= a.from);
        for p in (pos + 1).saturating_sub(window)..=pos {
            let tile = p / TILE;
            assert!(self.rings.live(r.slot).contains(&tile), "tile {tile} is not in the table");
            let place = match ahead.filter(|a| a.tile == tile) {
                Some(a) => Place::Converted(a.page),
                None => self.rings.place(r.slot, tile),
            };
            let want =
                cell(text, p) | if p >= r.pos0 && p - r.pos0 >= wrong { REJECTED } else { 0 };
            let (got, converted) = match place {
                Place::Exact(e) => (self.exact[e as usize][(p % TILE) as usize], false),
                Place::Converted(c) => (self.converted[c as usize][(p % TILE) as usize], true),
            };
            assert_eq!(got, want, "{r:?}, row {row}: cell {p} at {place:?}");
            if let Some(newest) = self.rings.shape.newest {
                let left = tile > 0 && (tile + 1) * TILE + newest <= rule;
                assert_eq!(converted, left, "{r:?}, row {row}: the form of tile {tile}");
            }
        }
    }

    /// The bytes of a checkpoint of `slot`.
    fn save(&mut self, slot: u32) -> Saved {
        let work = self.rings.settle_for_save(slot).unwrap();
        self.run(work);
        self.copy(slot)
    }

    /// The bytes of a checkpoint of `slot` at `cells`, inside its last step.
    fn save_inside(&mut self, slot: u32, cells: u32) -> Saved {
        let work = self.rings.settle_inside(slot, cells).unwrap();
        self.run(work);
        self.copy(slot)
    }

    fn copy(&self, slot: u32) -> Saved {
        let part =
            |pool: &[Tile], n: u32| pool[(slot * n) as usize..((slot + 1) * n) as usize].to_vec();
        (
            part(&self.exact, self.rings.shape.exact()),
            part(&self.converted, self.rings.shape.converted()),
        )
    }

    fn restore(&mut self, slot: u32, saved: &Saved) {
        self.rings.restored(slot);
        for (pool, from) in [(&mut self.exact, &saved.0), (&mut self.converted, &saved.1)] {
            let at = slot as usize * from.len();
            pool[at..at + from.len()].clone_from_slice(from);
        }
    }
}

fn prompt(slot: u32, pos0: u32, rows: u32) -> Reach {
    Reach { slot, pos0, rows, writes: true, settles: true }
}

fn draft(slot: u32, pos0: u32, rows: u32) -> Reach {
    Reach { settles: false, ..prompt(slot, pos0, rows) }
}

/// All rows are the sequence's.
const NONE_WRONG: u32 = u32::MAX;

fn shapes() -> impl Iterator<Item = RingShape> {
    FORMATS.into_iter().flat_map(|format| {
        [(200, 128), (512, 128), (2048, 512), (2048, 300), (129, 700), (1, 64)]
            .map(|(window, rows)| RingShape::new(window, (format, format), rows))
    })
}

#[test]
fn a_ring_has_the_entries_of_the_window_and_no_more() {
    let of = |format| {
        let shape = RingShape::new(2048, (format, format), 512);
        (shape.converted(), shape.exact(), shape.step_entries(1), shape.step_entries(4))
    };
    // 16 tiles of the window and 4 of a step.
    assert_eq!(of(CacheFormat::F16), (20, 0, 0, 0));
    assert_eq!(of(CacheFormat::Q8), (20, 0, 0, 0));
    // The window's converted tiles; the first tile and the newest ones; what a step adds.
    assert_eq!(of(CacheFormat::Q7), (16, 3, 4, 4));
    assert_eq!(of(CacheFormat::Q6), (16, 3, 4, 5));
    assert_eq!(of(CacheFormat::Q5), (16, 4, 3, 3));
    assert_eq!(of(CacheFormat::Q4), (15, 5, 3, 3));
    // The larger of the two formats' newest cells counts, and one format with a tile mean is
    // enough for exact entries.
    let mixed = RingShape::new(2048, (CacheFormat::Q8, CacheFormat::Q4), 512);
    assert_eq!(mixed, RingShape::new(2048, (CacheFormat::Q4, CacheFormat::Q8), 512));
    assert_eq!(mixed.exact(), 5);
}

/// Prompts in steps of every length up to the longest, then windows, long enough that the ring
/// wraps several times.
#[test]
fn every_row_reads_its_window_in_the_form_the_rule_gives_after_the_ring_wraps() {
    let mut rng = Rng(0x0051_1DE5);
    for shape in shapes() {
        let mut memory = Memory::new(shape, 1);
        let longest = shape.newest.map_or(16, |newest| newest.min(TILE)).min(shape.rows);
        let mut pos = 0;
        while pos < 4 * (shape.window + shape.rows) + 1024 {
            let (rows, wrong, settles) = match rng.below(3) {
                0 => (shape.rows, NONE_WRONG, true),
                1 => (1 + rng.below(shape.rows), NONE_WRONG, true),
                _ => {
                    let rows = 1 + rng.below(longest);
                    (rows, 1 + rng.below(rows), false)
                }
            };
            memory.step(&[(Reach { settles, ..prompt(0, pos, rows) }, 7, wrong)]);
            pos += rows.min(wrong);
            // Half of the commits are told before the next step.
            if !settles && rng.below(2) == 0 {
                memory.rings.settled(0, pos);
            }
        }
        // A window inside the newest cells never reads a converted tile.
        let (exact, reads) = (shape.newest.is_some(), shape.newest.unwrap_or(0) + 1 < shape.window);
        assert_eq!(memory.conversions > 0, exact && reads, "{shape:?}");
        assert_eq!(memory.moves > 0, exact && shape.step_entries(1) > 0, "{shape:?}");
    }
}

/// A step longer than a tile that starts at every offset in one, right after another one: the
/// longest there is, so it needs all the step entries.
#[test]
fn a_step_of_the_most_rows_at_every_offset_in_a_tile_has_its_entries() {
    for shape in shapes() {
        for offset in 0..TILE {
            let mut memory = Memory::new(shape, 1);
            let mut pos = 0;
            for rows in [offset.min(shape.rows), shape.rows, shape.rows, 1, shape.rows] {
                if rows > 0 {
                    memory.step(&[(prompt(0, pos, rows), 1, NONE_WRONG)]);
                }
                pos += rows;
            }
        }
    }
}

/// The rows of a step shared out among the sequences in every way that needs the most entries.
#[test]
fn the_step_entries_are_enough_for_every_way_to_share_a_step() {
    let mut rng = Rng(0x00C0_FFEE);
    for shape in shapes() {
        for slots in [1, 2, 4, 7] {
            let mut memory = Memory::new(shape, slots);
            let mut pos = vec![0u32; slots as usize];
            for _ in 0..60 {
                let mut left = shape.rows;
                let mut reaches = Vec::new();
                for slot in 0..slots {
                    let rows = match rng.below(4) {
                        0 => 98,
                        1 => 130,
                        2 => 1 + rng.below(left),
                        _ => 0,
                    };
                    let rows = rows.min(left);
                    if rows > 0 {
                        let at = &mut pos[slot as usize];
                        reaches.push((prompt(slot, *at, rows), slot, NONE_WRONG));
                        (*at, left) = (*at + rows, left - rows);
                    }
                }
                memory.step(&reaches);
            }
        }
    }
}

/// Two sequences whose steps alternate: what one leaves in the step entries is settled before
/// the other takes them.
#[test]
fn a_sequence_that_waits_keeps_its_ring_while_another_reads_a_prompt() {
    for shape in shapes() {
        let mut memory = Memory::new(shape, 2);
        let mut pos = [0u32; 2];
        for turn in 0..40u32 {
            let slot = turn % 2;
            let rows = if turn % 5 == 0 { 1 } else { shape.rows };
            memory.step(&[(prompt(slot, pos[slot as usize], rows), slot, NONE_WRONG)]);
            pos[slot as usize] += rows;
        }
    }
}

/// A checkpoint at every offset in a tile, after a long step or after a window with rejected
/// drafts, goes on in another slot: the sequence there reads what the first one reads.
#[test]
fn a_checkpoint_at_every_offset_in_a_tile_goes_on_in_another_slot() {
    for shape in shapes() {
        for offset in 0..TILE {
            let mut memory = Memory::new(shape, 2);
            // Another sequence was in the slot, and its last step is not settled yet.
            memory.step(&[(prompt(1, 0, shape.rows), 9, NONE_WRONG)]);
            let mut pos = 0;
            while pos < shape.window + 2 * shape.rows {
                memory.step(&[(prompt(0, pos, shape.rows), 1, NONE_WRONG)]);
                pos += shape.rows;
            }
            if offset > 0 {
                memory.step(&[(prompt(0, pos, offset.min(shape.rows)), 1, NONE_WRONG)]);
                pos += offset.min(shape.rows);
            }
            let after_step = (memory.save(0), pos);
            // A window of which two rows count.
            let rows = shape.newest.map_or(16, |newest| newest.min(TILE)).min(shape.rows);
            memory.step(&[(draft(0, pos, rows), 1, 2)]);
            pos += 2;
            memory.rings.settled(0, pos);
            let after_window = (memory.save(0), pos);
            for (saved, at) in [after_step, after_window] {
                memory.restore(1, &saved);
                // The rows after it are replayed in short steps, then the text goes on.
                let mut to = at;
                for rows in [1, 60.min(shape.rows), shape.rows, 1] {
                    memory.step(&[(prompt(1, to, rows), 1, NONE_WRONG)]);
                    to += rows;
                }
            }
            // The first sequence goes on as if nothing had happened.
            memory.step(&[(prompt(0, pos, shape.rows), 1, NONE_WRONG)]);
        }
    }
}

/// Checkpoints at positions inside a step, taken after it: a sequence that goes on from each of
/// them reads what it would read without the step, and the sequence itself goes on from the
/// step's end. Every offset of the step in a tile, every page boundary inside it and its ends.
#[test]
fn a_checkpoint_inside_a_step_is_taken_after_the_step() {
    for shape in shapes() {
        for offset in (0..TILE).step_by(9) {
            let mut memory = Memory::new(shape, 2);
            let mut pos = 0;
            let lead = [offset.min(shape.rows), shape.rows, shape.rows, shape.rows];
            for rows in lead.into_iter().filter(|rows| *rows > 0) {
                memory.step(&[(prompt(0, pos, rows), 1, NONE_WRONG)]);
                let (from, end) = (pos, pos + rows);
                let inside = (from + 1..end).filter(|at| at % TILE == 0 || at % 50 == 0);
                let saves: Vec<(u32, Saved)> =
                    inside.map(|at| (at, memory.save_inside(0, at))).collect();
                pos = end;
                for (at, saved) in saves {
                    memory.restore(1, &saved);
                    let mut to = at;
                    for rows in [1, 40.min(shape.rows), shape.rows, shape.rows] {
                        memory.step(&[(prompt(1, to, rows), 1, NONE_WRONG)]);
                        to += rows;
                    }
                }
            }
            memory.step(&[(prompt(0, pos, shape.rows), 1, NONE_WRONG)]);
        }
    }
    // Only a position of a step whose rows are certain.
    let mut memory = Memory::new(RingShape::new(512, (CacheFormat::Q8, CacheFormat::Q8), 128), 1);
    memory.step(&[(prompt(0, 0, 100), 1, NONE_WRONG)]);
    assert!(memory.rings.settle_inside(0, 101).is_err());
    memory.step(&[(draft(0, 100, 8), 1, 8)]);
    assert!(memory.rings.settle_inside(0, 104).is_err());
}

/// A window reaches past the position from which its first tile is read converted, and its commit
/// never comes: how many of its rows count is not known, so there is nothing to save.
#[test]
fn a_checkpoint_behind_a_window_without_its_commit_is_refused() {
    for format in FORMATS {
        let mut memory = Memory::new(RingShape::new(512, (format, format), 128), 2);
        for (pos, rows) in [(0, 128), (128, 128), (256, 124)] {
            memory.step(&[(prompt(0, pos, rows), 1, NONE_WRONG)]);
        }
        memory.step(&[(draft(0, 380, 8), 1, 8), (prompt(1, 0, 20), 2, NONE_WRONG)]);
        let error = memory.rings.settle_for_save(0).unwrap_err();
        assert!(error.contains("slot 0 has a draft window without a commit"), "{error}");
        // Another sequence's checkpoint does not depend on it.
        assert!(memory.rings.settle_for_save(1).is_ok());
        memory.rings.settled(0, 386);
        let saved = memory.save(0);
        memory.restore(1, &saved);
        memory.step(&[(prompt(1, 386, 40), 1, NONE_WRONG)]);
    }
}

/// A request that is cancelled in the middle of a tile that is not converted: the slot goes to
/// another text at once, and the same text comes back from its checkpoint later.
#[test]
fn a_cancelled_sequence_leaves_its_slot_and_comes_back_from_its_checkpoint() {
    for shape in shapes() {
        let mut memory = Memory::new(shape, 1);
        let mut pos = 0;
        while pos < shape.window + shape.rows {
            memory.step(&[(prompt(0, pos, shape.rows), 1, NONE_WRONG)]);
            pos += shape.rows;
        }
        memory.step(&[(prompt(0, pos, 40), 1, NONE_WRONG)]);
        pos += 40;
        let saved = memory.save(0);
        // It is cancelled with a window on the way, whose commit never comes.
        memory.step(&[(draft(0, pos, 8), 1, 1)]);
        let mut other = 0;
        for rows in [shape.rows, 30, shape.rows] {
            memory.step(&[(prompt(0, other, rows), 2, NONE_WRONG)]);
            other += rows;
        }
        memory.restore(0, &saved);
        for rows in [25, shape.rows, 1] {
            memory.step(&[(prompt(0, pos, rows), 1, NONE_WRONG)]);
            pos += rows;
        }
    }
}

/// Where a tile leaves the newest cells inside a draft window it is converted once, however many
/// windows reach across the position.
#[test]
fn a_tile_that_leaves_inside_a_window_is_converted_once() {
    let shape = RingShape::new(512, (CacheFormat::Q5, CacheFormat::Q5), 128);
    let mut memory = Memory::new(shape, 1);
    for pos in [0, 128, 256] {
        memory.step(&[(prompt(0, pos, if pos == 256 { 124 } else { 128 }), 1, NONE_WRONG)]);
    }
    assert_eq!(memory.conversions, 0);
    // 128 newest cells: tile 1 ends at 256 and is read converted from cell 384 on.
    for pos in 380..384 {
        memory.step(&[(draft(0, pos, 8), 1, 1)]);
        let ahead = memory.rings.ahead(0).unwrap();
        assert_eq!((ahead.from, ahead.tile), (384, 1));
        assert_eq!(memory.conversions, 1);
    }
    memory.step(&[(draft(0, 384, 8), 1, 8)]);
    assert_eq!((memory.rings.ahead(0), memory.conversions), (None, 1));
}

/// A ring with exact entries holds a tile's bytes for one position only: a sequence that goes on
/// anywhere else is refused instead of reading another text.
#[test]
fn a_sequence_that_goes_on_elsewhere_is_refused() {
    let of = |format| {
        let mut rings = Rings::new(RingShape::new(512, (format, format), 128), 1);
        rings.prepare(&[prompt(0, 0, 128)]).unwrap();
        rings.prepare(&[draft(0, 128, 8)]).unwrap();
        rings
    };
    assert!(of(CacheFormat::Q6).prepare(&[prompt(0, 130, 4)]).is_ok(), "two rows count");
    assert!(of(CacheFormat::Q6).prepare(&[prompt(0, 0, 4)]).is_ok(), "a new sequence");
    let error = of(CacheFormat::Q6).prepare(&[prompt(0, 137, 4)]).unwrap_err();
    assert!(error.contains("goes on at cell 137") && error.contains("128..=136"), "{error}");
    let mut rings = of(CacheFormat::Q6);
    rings.settled(0, 131);
    rings.settle();
    assert!(rings.prepare(&[prompt(0, 130, 4)]).is_err());
    rings.restored(0);
    assert!(rings.prepare(&[prompt(0, 130, 4)]).is_ok(), "a checkpoint's position is its own");
}
