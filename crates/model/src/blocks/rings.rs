//! Where the tiles of a sliding-window ring lie, for every format of K and V.
//!
//! A layer that attends to the newest `window` cells keeps them in a ring of
//! its sequence, outside the engine's pages. This is the ring's part of what
//! [`super::forms`] is for the pages, and it follows the same rule for the
//! form of a tile: with `q7` to `q4` the first tile and the newest cells are
//! **exact** (`f16`) entries, every other tile is **converted** once it is full
//! and has left the newest cells, and a row reads a tile converted from the
//! position at which that happens. So a layer reads from its ring what it would
//! read from the pages, byte for byte.
//!
//! A page has one cell range for its life; the entries of a ring are used again
//! and again. So there is no allocator here: where a tile lies follows from the
//! sequence's slot and its position, and a checkpoint is the bytes of the
//! slot's entries and nothing else. Per sequence and layer:
//!
//! - **Converted entries**, tile `t` in number `t % converted`: every tile of
//!   the window that is converted ([`RingShape::converted`]). `f16` and `q8`
//!   have no exact entries: a step writes its cells here, so there the ring
//!   also holds the tiles of a step.
//! - **Exact entries**, tile `t` in number `t % newest_tiles`: the tiles of the
//!   newest cells, enough for a step of generation ([`RingShape::newest_tiles`]),
//!   and one more for the first tile, which is exact as long as the window
//!   sees it.
//!
//! The tiles a prompt step appends beyond those lie in **step entries**, exact
//! too, which all sequences share ([`RingShape::step_entries`]).
//!
//! What a step leaves is **settled** before the next step, whichever sequences
//! that has, and before a checkpoint is saved ([`Rings::settle_for_save`]): the tiles
//! of the window that left the newest cells are converted, and those still among them move
//! from the step entries to the sequence's own. Between steps the entries
//! therefore depend on the sequence's position alone, and a restored sequence
//! needs only [`Rings::restored`]. The ring after a step also holds the window of every
//! position inside the step: a checkpoint there is saved after the step, from the entries
//! settled to that position ([`Rings::settle_inside`]), and cuts no step.
//!
//! Everything here is plain data; the K/V group launches the conversions and
//! the copies and writes the table.

use ares_gpu::{CacheFormat, CacheGeometry};

use super::forms::{Ahead, Convert, Reach};
use super::kv::{has_exact, newest_cells};

/// Cells of a tile.
const TILE: u32 = ares_cuda::ENTRY_CELLS;

/// The tiles of a window of `window` cells and of a step of `rows` rows. A context of no more
/// tiles needs no ring, whatever the formats.
pub(crate) fn span_tiles(window: u32, rows: u32) -> u32 {
    window.div_ceil(TILE) + rows.max(1).div_ceil(TILE)
}

/// The size of the rings of a model's sliding layers, in entries of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RingShape {
    /// The widest window of the layers, in cells.
    window: u32,
    /// The most rows of a step.
    rows: u32,
    /// The newest cells that stay exact; `None` for formats without exact entries.
    newest: Option<u32>,
}

impl RingShape {
    /// The rings of layers whose widest window is `window` cells, with K and V in `formats`,
    /// for steps of up to `rows` rows.
    pub(crate) fn new(window: u32, formats: (CacheFormat, CacheFormat), rows: u32) -> Self {
        let newest = has_exact(formats.0, formats.1).then(|| newest_cells(formats.0, formats.1));
        Self { window, rows: rows.max(1), newest }
    }

    /// The converted entries of a sequence.
    ///
    /// Without exact entries a step writes the cells of all its rows before any row reads, and
    /// its first row reads back to `window - 1` cells before itself, so the live span is
    /// `window + rows - 1` cells: the cell of position `p` is `p % (128 * entries)`, and
    /// [`span_tiles`] entries hold the span.
    ///
    /// With them a converted tile is whole. A step that starts at `p` reads tiles from the one
    /// of cell `p + 1 - window` on, and finds converted those that ended `newest` cells before
    /// its last position; a prompt's rows all count as at `p`, a draft window has at most
    /// `min(newest, 128)` rows (`forms::window_limit`).
    pub(crate) fn converted(&self) -> u32 {
        match self.newest {
            None => span_tiles(self.window, self.rows),
            Some(newest) => {
                (self.window + newest.min(TILE)).saturating_sub(2 + newest).div_ceil(TILE).max(1)
            }
        }
    }

    /// The exact entries of a sequence for its newest tiles: those a step of generation at any
    /// position reads and writes, from the first tile that is not converted to the tile of the
    /// last row of a draft window. 0 without exact entries.
    pub(crate) fn newest_tiles(&self) -> u32 {
        self.newest.map_or(0, |newest| (newest + newest.min(TILE) - 1).div_ceil(TILE) + 1)
    }

    /// The exact entries of a sequence: its newest tiles and the first tile.
    pub(crate) fn exact(&self) -> u32 {
        self.newest.map_or(0, |_| self.newest_tiles() + 1)
    }

    /// The exact entries that the sequences of a step share, at most `slots`: a sequence whose
    /// step appends `n` rows has at most `ceil((newest + n - 1) / 128) + 1` exact tiles, of
    /// which it keeps `newest_tiles` in its own.
    pub(crate) fn step_entries(&self, slots: u32) -> u32 {
        let Some(newest) = self.newest else { return 0 };
        // The rows from which on a sequence needs one; each one more takes a tile of rows.
        let first = TILE * (self.newest_tiles() - 1) + 2 - newest;
        (1..=slots)
            .take_while(|sequences| sequences * first <= self.rows)
            .map(|sequences| sequences + (self.rows - sequences * first) / TILE)
            .max()
            .unwrap_or(0)
    }

    /// The bytes of a sequence's converted and exact entries in a layer of `geo`.
    pub(crate) fn sequence_bytes(&self, geo: &CacheGeometry) -> (u64, u64) {
        (
            u64::from(self.converted()) * geo.converted_entry_bytes(),
            u64::from(self.exact()) * geo.exact_entry_bytes(),
        )
    }

    /// The bytes of the step entries in a layer of `geo` for `slots` sequences.
    pub(crate) fn step_bytes(&self, geo: &CacheGeometry, slots: u32) -> u64 {
        u64::from(self.step_entries(slots)) * geo.exact_entry_bytes()
    }

    /// The first tile that a row at `pos` does not read converted: the tiles from 1 up to it
    /// ended `newest` cells before `pos`. The first tile is never converted, so this is at
    /// least 1.
    fn first_exact(newest: u32, pos: u32) -> u32 {
        (pos.saturating_sub(newest) / TILE).max(1)
    }
}

/// Where a tile of a sequence lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// The number of an entry of the layer's exact pool.
    Exact(u32),
    /// The number of an entry of the layer's converted pool.
    Converted(u32),
}

/// A tile that moves from a step entry to the sequence's own: two entries of the exact pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Move {
    pub from: u32,
    pub to: u32,
}

/// What a step left to do for a sequence, or has to do before it runs: the conversions first,
/// then the moves, each in any order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work {
    pub convert: Vec<Convert>,
    pub moves: Vec<Move>,
}

/// The last step of a sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    pos0: u32,
    end: u32,
    /// The first exact tile of the step after the first tile.
    first: u32,
    /// The number of the step entry of tile `first + newest_tiles`.
    base: u32,
    /// The first tile after the first one that is not in its converted entry: `first`, or the
    /// one behind it when a draft window converted that ahead.
    done: u32,
    /// The cells that are certain, once they are known.
    cells: Option<u32>,
    /// The last position inside the step that was settled for a checkpoint.
    saved: u32,
}

/// A sequence slot's ring.
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    /// The cells of the sequence and the first tile (from 1 on) that is not in its converted
    /// entry, once it is settled; `None` when the entries are those of a settled sequence at
    /// whatever position the next step starts: a new one, or one a checkpoint brought back.
    settled: Option<(u32, u32)>,
    /// The last step, until it is settled.
    step: Option<Step>,
}

/// The rings of the sequences of a K/V group.
#[derive(Debug)]
pub(crate) struct Rings {
    shape: RingShape,
    slots: Vec<Slot>,
    ahead: Vec<Ahead>,
}

impl Rings {
    pub(crate) fn new(shape: RingShape, slots: u32) -> Self {
        Self { shape, slots: vec![Slot::default(); slots as usize], ahead: Vec::new() }
    }

    /// The entries of a layer's exact pool: every sequence's own, then the step entries.
    pub(crate) fn exact_entries(&self) -> u32 {
        let slots = self.slots.len() as u32;
        slots * self.shape.exact() + self.shape.step_entries(slots)
    }

    /// The number of the converted entry of `tile`.
    fn converted(&self, slot: u32, tile: u32) -> u32 {
        let entries = self.shape.converted();
        slot * entries + tile % entries
    }

    /// The number of the sequence's own exact entry of `tile`.
    fn own(&self, slot: u32, tile: u32) -> u32 {
        let newest = self.shape.newest_tiles();
        slot * self.shape.exact() + if tile == 0 { newest } else { tile % newest }
    }

    /// The number of the exact entry of `tile` in `step`.
    fn exact(&self, slot: u32, step: &Step, tile: u32) -> u32 {
        match tile.checked_sub(step.first + self.shape.newest_tiles()) {
            Some(beyond) => step.base + beyond,
            None => self.own(slot, tile),
        }
    }

    /// Where `tile` of the sequence in `slot` lies for the step last prepared.
    pub(crate) fn place(&self, slot: u32, tile: u32) -> Place {
        match self.slots[slot as usize].step {
            Some(step) if self.shape.newest.is_some() && (tile == 0 || tile >= step.first) => {
                Place::Exact(self.exact(slot, &step, tile))
            }
            _ => Place::Converted(self.converted(slot, tile)),
        }
    }

    /// The tiles of the sequence in `slot` that the rows of the step last prepared read or
    /// write: from the first tile of the window of its first row on.
    pub(crate) fn live(&self, slot: u32) -> std::ops::Range<u32> {
        let Some(step) = self.slots[slot as usize].step else { return 0..0 };
        self.first_live(step.pos0)..step.end.div_ceil(TILE)
    }

    /// The first tile that a row at `pos` or behind it reads.
    fn first_live(&self, pos: u32) -> u32 {
        (pos + 1).saturating_sub(self.shape.window) / TILE
    }

    /// The slot holds the entries of a checkpoint from now on.
    pub(crate) fn restored(&mut self, slot: u32) {
        self.slots[slot as usize] = Slot::default();
    }

    /// The first `cells` cells of the sequence in `slot` are certain.
    pub(crate) fn settled(&mut self, slot: u32, cells: u32) {
        if let Some(step) = &mut self.slots[slot as usize].step {
            step.cells = Some(cells);
        }
    }

    /// [`Rings::settle`] before a checkpoint of `slot` is saved. A slot whose last step is a draft
    /// window without a commit has no position that a checkpoint could hold.
    pub(crate) fn settle_for_save(&mut self, slot: u32) -> Result<Work, String> {
        if self.slots[slot as usize].step.is_some_and(|step| step.cells.is_none()) {
            return Err(format!("slot {slot} has a draft window without a commit"));
        }
        Ok(self.settle())
    }

    /// Settles what the last steps left, for every sequence whose cells are certain.
    fn settle(&mut self) -> Work {
        let mut work = Work::default();
        for slot in 0..self.slots.len() as u32 {
            self.settle_slot(slot, &mut work);
        }
        work
    }

    fn settle_slot(&mut self, slot: u32, work: &mut Work) {
        let Some(step) = self.slots[slot as usize].step else { return };
        let Some(cells) = step.cells else { return };
        let done = self.settle_to(slot, &step, cells, work);
        self.slots[slot as usize] = Slot { settled: Some((cells, done)), step: None };
    }

    /// The work that makes the sequence's own entries, after the rows of its last step, those
    /// of its first `cells` cells, a position inside the step: what a checkpoint there holds.
    /// The cells behind the position that lie in them are written again by whoever goes on from
    /// it. The entries of the step stay, so that later positions and the step's end can follow,
    /// in this order.
    pub(crate) fn settle_inside(&mut self, slot: u32, cells: u32) -> Result<Work, String> {
        let step = self.slots[slot as usize].step;
        let Some(step) = step.filter(|s| {
            s.cells == Some(s.end) && (s.pos0..=s.end).contains(&cells) && cells >= s.saved
        }) else {
            return Err(format!("slot {slot} has no certain step around cell {cells}"));
        };
        let mut work = Work::default();
        let done = self.settle_to(slot, &step, cells, &mut work);
        self.slots[slot as usize].step = Some(Step { done, saved: cells, ..step });
        Ok(work)
    }

    /// The conversions and moves of `step` up to `cells` cells of its sequence; the first tile
    /// that is not converted after them.
    fn settle_to(&self, slot: u32, step: &Step, cells: u32, work: &mut Work) -> u32 {
        let mut done = step.done;
        if let Some(newest) = self.shape.newest {
            let first = RingShape::first_exact(newest, cells);
            // Of a step longer than the window, the tiles that no later row reads are left out:
            // their converted entries are the later tiles' too.
            let read = done.max(self.first_live(cells));
            work.convert.extend((read..first).map(|tile| Convert {
                exact: self.exact(slot, step, tile),
                page: self.converted(slot, tile),
            }));
            let beyond = (step.first + self.shape.newest_tiles()).max(first);
            work.moves.extend(
                (beyond..cells.div_ceil(TILE)).map(|tile| Move {
                    from: self.exact(slot, step, tile),
                    to: self.own(slot, tile),
                }),
            );
            done = done.max(first);
        }
        done
    }

    /// Prepares a step: settles the sequences, then gives the tiles of the step's rows their
    /// entries ([`Rings::place`]). Every row of a step writes its ring, a replay's too. With a
    /// draft window, the tile that leaves the newest cells inside it is converted and keeps its
    /// exact entry ([`Rings::ahead`]), as in the pages.
    pub(crate) fn prepare(&mut self, reaches: &[Reach]) -> Result<Work, String> {
        self.ahead.clear();
        // A sequence that goes on says where it stands; what a sequence before it left in the
        // slot of one that starts is not looked at again.
        for r in reaches {
            if r.pos0 == 0 {
                self.restored(r.slot);
            }
            self.goes_on(r)?;
            self.settled(r.slot, r.pos0);
        }
        let mut work = self.settle();
        let mut base = self.slots.len() as u32 * self.shape.exact();
        for r in reaches {
            let (end, newest) = (r.pos0 + r.rows, self.shape.newest);
            let first = newest.map_or(0, |newest| RingShape::first_exact(newest, r.pos0));
            let Slot { settled, step } = self.slots[r.slot as usize];
            if step.is_some() {
                return Err(format!("the sequence of slot {} has two runs in a step", r.slot));
            }
            let mut done = settled.map_or(first, |(_, done)| done);
            // Only a tile that was full before the window leaves inside it: its cells are
            // certain.
            if let Some(newest) = newest.filter(|_| !r.settles && r.rows > 1) {
                let leaving = first..RingShape::first_exact(newest, end - 1);
                for tile in leaving.filter(|tile| (tile + 1) * TILE <= r.pos0) {
                    let page = self.converted(r.slot, tile);
                    let from = newest + (tile + 1) * TILE;
                    if tile < self.first_live(from) {
                        continue;
                    }
                    self.ahead.push(Ahead { slot: r.slot, from, tile, page });
                    if tile >= done {
                        // Its own entry, or the step entry it moves from after the conversions.
                        let own = self.own(r.slot, tile);
                        let moved = work.moves.iter().find(|m| m.to == own);
                        let exact = moved.map_or(own, |m| m.from);
                        work.convert.push(Convert { exact, page });
                        done = tile + 1;
                    }
                }
            }
            let cells = r.settles.then_some(end);
            let step = Step { pos0: r.pos0, end, first, base, done, cells, saved: r.pos0 };
            self.slots[r.slot as usize] = Slot { settled: None, step: Some(step) };
            if newest.is_some() {
                base += end.div_ceil(TILE).saturating_sub(first + self.shape.newest_tiles());
            }
        }
        if base > self.exact_entries() {
            return Err(format!(
                "a step needs {base} exact entries of the sliding-window rings, which have {}",
                self.exact_entries()
            ));
        }
        Ok(work)
    }

    /// Whether the sequence of `r` goes on where its slot's ring stands. The entries of a tile
    /// are used again, so a ring with exact entries cannot be read at another position.
    fn goes_on(&self, r: &Reach) -> Result<(), String> {
        let slot = self.slots[r.slot as usize];
        let stands = match (slot.step, slot.settled) {
            (Some(step), _) => match step.cells {
                Some(cells) => cells..=cells,
                None => step.pos0..=step.end,
            },
            (None, Some((cells, _))) => cells..=cells,
            (None, None) => return Ok(()),
        };
        if self.shape.newest.is_none() || stands.contains(&r.pos0) {
            return Ok(());
        }
        Err(format!(
            "the sequence of slot {} goes on at cell {}, its sliding-window ring stands at {stands:?}",
            r.slot, r.pos0
        ))
    }

    /// The tile that the rows of the draft window of `slot` read converted from a position
    /// inside the window on, in the step last prepared.
    pub(crate) fn ahead(&self, slot: u32) -> Option<Ahead> {
        self.ahead.iter().copied().find(|a| a.slot == slot)
    }
}

#[cfg(test)]
mod tests;
