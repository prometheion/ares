//! The **far pool** of a K/V group: the converted entries of the pages from
//! `near` on, in page-locked host memory that the device reads and writes over
//! its link (the K/V of a context beyond VRAM).
//!
//! A group whose pages do not all fit in VRAM keeps the converted entries of
//! its first `near` pages in the engine's pool on the device, as every group
//! does, and those of the pages from `near` on here. The device's table names
//! such a page with [`ares_cuda::FAR_ENTRY`] and its slot in this pool, page
//! minus `near`; the attention kernels read the same bytes from either pool.
//! What attention reads past the indexer's dense limit is a list of a few
//! thousand cells, so a page far away costs a step only the cells that are
//! picked from it.
//!
//! The pool is one range of address space per device part, an array of slots
//! per layer one after the other, of which pieces are locked, mapped for the
//! device and booked in the engine's RAM limit as the far pages come into use
//! ([`FarPool::lock_wanted`]), and given back when no page in use lies in them
//! ([`FarPool::release_unwanted`]). Both happen between steps: a lock is the
//! driver's and an unlock waits for the device. The kernels and the copies
//! find the slots through an [`ares_gpu::FarTable`]: on CUDA the layer's
//! range, which the device reads at its host addresses; on Vulkan a table of
//! the pieces' addresses, each locked piece being an import at an address of
//! its own (`docs/dev/architecture/vulkan.md`, "The far pool"). On a device
//! that takes no host pages (AMD's Vulkan drivers, #438) a piece is instead one
//! allocation of the driver's memory holding the slots of all its layers
//! ([`ares_runtime::ContextRegion::lock_piece`]), and the region's address space is only
//! the sizes of the layers' arrays.

pub(crate) mod copies;
pub(crate) mod pools;

use std::ops::Range;
use std::sync::Arc;

use ares_cuda::{DevicePtr, FAR_ENTRY};
use ares_gpu::FarTable;
use ares_runtime::{ContextLock, ContextRegion, ContextShort, ModelError, PinnedRam};

use super::{PAGE_ENTRY, invalid};

pub(crate) use copies::{FarCopies, FarTotals, copies_bytes, far_copies_paused};
pub(crate) use pools::{FarPools, NoTier, Yield};

/// The bytes a piece of the pool takes over all its layers, about: what is
/// locked at a time. A lock costs about half a millisecond per MiB, so a piece
/// is a stall of a few tens of milliseconds once in many thousand cells.
const PIECE: u64 = 64 << 20;

/// The fewest pieces a pool is cut into.
const PIECES_AT_LEAST: u32 = 8;

/// The device's entry of page `page` of a group whose first `near` pages are
/// in VRAM: the page in the pool on the device, or its slot in the far pool.
pub(crate) fn converted_entry(near: Option<u32>, page: u32) -> u32 {
    match near {
        Some(near) if page >= near => PAGE_ENTRY | FAR_ENTRY | (page - near),
        _ => page | PAGE_ENTRY,
    }
}

/// What a group needs of its far pool: where the pages begin to be far, and
/// the table of its layers' slots (what the kernels take, where a slot lies for
/// a copy, and the slots of a piece: a copy of the driver's must not cross from
/// one piece to the next, each being a registration of its own).
#[derive(Clone, Debug)]
pub(crate) struct FarLayers {
    pub near: u32,
    pub table: Arc<FarTable>,
}

impl FarLayers {
    /// What the kernels take as the far pool of the group's `layer`-th layer.
    pub fn kernels(&self, layer: usize) -> Result<DevicePtr, ModelError> {
        Ok(self.table.kernels(layer)?)
    }

    /// Where far slot `slot` of the group's `layer`-th layer lies for a copy.
    pub fn slot(&self, layer: usize, slot: u32) -> DevicePtr {
        self.table.slot(layer, slot)
    }

    /// The slots of a piece.
    pub fn piece_slots(&self) -> u32 {
        self.table.piece_slots()
    }
}

/// The far pool of one device part.
#[derive(Debug)]
pub struct FarPool {
    region: ContextRegion,
    near: u32,
    /// Slots of each layer: the pages from `near` on.
    capacity: u32,
    /// Per layer: the bytes of a converted entry, and where its array starts
    /// in the region.
    entries: Vec<u64>,
    offsets: Vec<usize>,
    /// Slots of a piece, and the locks of every piece that is locked: one per
    /// layer.
    piece_slots: u32,
    pieces: Vec<Option<Vec<ContextLock>>>,
    /// Where the device finds the slots.
    table: Arc<FarTable>,
}

impl FarPool {
    /// The pool of a part whose layers have converted entries of `entries`
    /// bytes each, for the pages `near..pages`, in `ram` for `device`.
    /// Nothing is locked yet.
    pub(crate) fn new(
        ram: &PinnedRam,
        device: ares_gpu::HostDevice,
        near: u32,
        pages: u32,
        entries: &[u64],
    ) -> Result<Self, ModelError> {
        if near >= pages || entries.is_empty() {
            return Err(invalid(format!(
                "a far pool for pages {near}..{pages} of {} layers",
                entries.len()
            )));
        }
        let capacity = pages - near;
        // A piece of every layer starts on a page of the host: its slots are
        // a multiple of what makes a layer's piece whole pages.
        let unit =
            entries.iter().map(|e| 4096 / gcd(*e, 4096)).fold(1u64, |a, b| a / gcd(a, b) * b);
        let all: u64 = entries.iter().sum();
        // A small pool still grows in steps: at least eight pieces.
        let most = (PIECE / all.max(1)).min(u64::from(capacity.div_ceil(PIECES_AT_LEAST)));
        let piece_slots = most.max(1).next_multiple_of(unit);
        let piece_slots = u32::try_from(piece_slots).unwrap_or(u32::MAX).min(capacity).max(1);
        let mut offsets = Vec::with_capacity(entries.len());
        let mut at = 0usize;
        for entry in entries {
            offsets.push(at);
            at += (u64::from(capacity) * entry).next_multiple_of(4096) as usize;
        }
        let n_pieces = capacity.div_ceil(piece_slots);
        let region = ram.context_region(device.clone(), at)?;
        let base = region.base();
        let starts: Vec<DevicePtr> = offsets.iter().map(|at| base.offset(*at as u64)).collect();
        let table = Arc::new(device.far_table(&starts, entries, n_pieces, piece_slots)?);
        Ok(Self {
            region,
            near,
            capacity,
            entries: entries.to_vec(),
            offsets,
            piece_slots,
            pieces: (0..n_pieces).map(|_| None).collect(),
            table,
        })
    }

    /// The first page that is far.
    pub fn near(&self) -> u32 {
        self.near
    }

    /// The far slots of each layer: the pages from [`FarPool::near`] on.
    pub fn slots(&self) -> u32 {
        self.capacity
    }

    /// The bytes of one layer's converted entry of a page, the most of its
    /// layers: what a copy of one layer's far slots takes per slot.
    pub fn entry_bytes(&self) -> u64 {
        self.entries.iter().copied().max().unwrap_or(0)
    }

    /// What the group needs to address the pool.
    pub(crate) fn layers(&self) -> FarLayers {
        FarLayers { near: self.near, table: self.table.clone() }
    }

    /// The bytes of piece `piece` in layer `layer`, and where they start in
    /// the region.
    fn span(&self, piece: usize, layer: usize) -> (usize, usize) {
        let first = piece as u64 * u64::from(self.piece_slots);
        let end = (first + u64::from(self.piece_slots)).min(u64::from(self.capacity));
        let entry = self.entries[layer];
        let start = (first * entry) as usize;
        let stop = if end == u64::from(self.capacity) {
            (end * entry).next_multiple_of(4096) as usize
        } else {
            (end * entry) as usize
        };
        (self.offsets[layer] + start, stop - start)
    }

    /// The bytes of piece `piece` over all layers.
    fn piece_bytes(&self, piece: usize) -> u64 {
        (0..self.entries.len()).map(|l| self.span(piece, l).1 as u64).sum()
    }

    /// The pieces a pool needs locked when the far slots `live` (one flag per
    /// slot, from slot 0; slots past its end are free) hold pages in use:
    /// every piece with a page in use, and the piece after the last of them,
    /// for the pages the next steps take.
    pub fn wanted(&self, live: &[bool]) -> Vec<bool> {
        let mut wanted = used_pieces(live, self.piece_slots, self.pieces.len());
        let spare = wanted.iter().rposition(|w| *w).map_or(0, |last| last + 1);
        if let Some(piece) = wanted.get_mut(spare) {
            *piece = true;
        }
        wanted
    }

    /// The bytes the pool holds locked with the pieces `wanted`.
    pub fn bytes_of(&self, wanted: &[bool]) -> u64 {
        (0..self.pieces.len())
            .filter(|p| wanted.get(*p) == Some(&true))
            .map(|p| self.piece_bytes(p))
            .sum()
    }

    /// The bytes locked now.
    pub fn locked(&self) -> u64 {
        (0..self.pieces.len())
            .filter(|p| self.pieces[*p].is_some())
            .map(|p| self.piece_bytes(p))
            .sum()
    }

    /// Gives back the pieces that are not `wanted`, between steps: their
    /// pages are free, and the memory goes back to the system and the books.
    pub fn release_unwanted(&mut self, wanted: &[bool]) -> Result<(), ModelError> {
        for (piece, lock) in self.pieces.iter_mut().enumerate() {
            if wanted.get(piece) != Some(&true) && lock.take().is_some() {
                for layer in 0..self.entries.len() {
                    self.table.set(layer, piece as u32, None)?;
                }
            }
        }
        Ok(self.table.publish()?)
    }

    /// Locks the pieces `wanted`, between steps. `Err(Ok(short))` when the
    /// RAM limit has no room for a piece now: the owner makes room (the tier
    /// of experts gives pieces up) and asks again.
    pub fn lock_wanted(&mut self, wanted: &[bool]) -> Result<(), Result<ContextShort, ModelError>> {
        let locked = self.lock_pieces(wanted);
        // What was locked before a piece failed is in the table too.
        let published = self.table.publish().map_err(|e| Err(e.into()));
        locked.and(published)
    }

    fn lock_pieces(&mut self, wanted: &[bool]) -> Result<(), Result<ContextShort, ModelError>> {
        for piece in 0..self.pieces.len() {
            if wanted.get(piece) != Some(&true) || self.pieces[piece].is_some() {
                continue;
            }
            let locks = if self.region.in_place() {
                let mut locks = Vec::with_capacity(self.entries.len());
                for layer in 0..self.entries.len() {
                    let (at, len) = self.span(piece, layer);
                    // A lock that fails gives back the layers before it as they drop.
                    locks.push(self.region.lock(at, len)?);
                }
                locks
            } else {
                // A device that takes no host pages (AMD's Vulkan drivers) has one allocation of
                // the driver's for all the layers of the piece (#438).
                let spans: Vec<(usize, usize)> =
                    (0..self.entries.len()).map(|layer| self.span(piece, layer)).collect();
                self.region.lock_piece(&spans)?
            };
            for (layer, lock) in locks.iter().enumerate() {
                self.table
                    .set(layer, piece as u32, Some(lock.device_ptr()))
                    .map_err(|e| Err(e.into()))?;
            }
            self.pieces[piece] = Some(locks);
        }
        Ok(())
    }

    /// Locks every piece: for a driver that keeps no books of its pages.
    pub fn lock_all(&mut self) -> Result<(), Result<ContextShort, ModelError>> {
        self.lock_wanted(&vec![true; self.pieces.len()])
    }
}

/// Which of `pieces` pieces of `piece_slots` slots each hold one of the far slots `live`.
fn used_pieces(live: &[bool], piece_slots: u32, pieces: usize) -> Vec<bool> {
    let mut used = vec![false; pieces];
    for (slot, _) in live.iter().enumerate().filter(|(_, l)| **l) {
        if let Some(piece) = used.get_mut(slot / piece_slots as usize) {
            *piece = true;
        }
    }
    used
}

/// The first of the far slots `free` that lies in a piece with one of `live` in it, in every pool:
/// `pools` has the slots of a piece and the number of pieces of each.
fn slot_beside(
    free: impl IntoIterator<Item = u32>,
    live: &[bool],
    pools: &[(u32, usize)],
) -> Option<u32> {
    let used: Vec<_> =
        pools.iter().map(|(slots, n)| (*slots, used_pieces(live, *slots, *n))).collect();
    free.into_iter().find(|slot| {
        used.iter().all(|(slots, used)| used.get((slot / slots) as usize) == Some(&true))
    })
}

/// `slots` of a far pool, each named any number of times and in any order, as runs of neighbours.
pub(crate) fn runs_of(mut slots: Vec<u32>) -> Vec<Range<u32>> {
    slots.sort_unstable();
    let mut runs: Vec<Range<u32>> = Vec::new();
    for slot in slots {
        match runs.last_mut() {
            Some(run) if slot <= run.end => run.end = run.end.max(slot + 1),
            _ => runs.push(slot..slot + 1),
        }
    }
    runs
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_far_page_is_named_by_its_slot_in_the_far_pool() {
        assert_eq!(converted_entry(None, 7), PAGE_ENTRY | 7);
        assert_eq!(converted_entry(Some(8), 7), PAGE_ENTRY | 7);
        assert_eq!(converted_entry(Some(8), 8), PAGE_ENTRY | FAR_ENTRY);
        assert_eq!(converted_entry(Some(8), 13), PAGE_ENTRY | FAR_ENTRY | 5);
    }

    #[test]
    fn a_slot_beside_those_in_use_needs_no_other_piece() {
        // Slots 0 to 3 and 9 are in use, in a pool with pieces of 4 slots and in one of 3.
        let live: Vec<bool> = (0..12).map(|slot| slot < 4 || slot == 9).collect();
        let free = || (0..16).filter(|slot| live.get(*slot as usize) != Some(&true));
        assert_eq!(used_pieces(&live, 4, 4), [true, false, true, false]);
        assert_eq!(slot_beside(free(), &live, &[(4, 4)]), Some(8), "the piece 4..8 is not locked");
        assert_eq!(slot_beside(free(), &live, &[(4, 4), (3, 6)]), Some(10), "nor is 6..9 there");
        assert_eq!(slot_beside(free(), &live[..4], &[(4, 4)]), None, "the pieces in use are full");
    }

    #[test]
    fn slots_become_runs_of_neighbours() {
        assert_eq!(runs_of(vec![7, 3, 4, 4, 9, 8, 0]), [0..1, 3..5, 7..10]);
        assert!(runs_of(Vec::new()).is_empty());
    }

    #[test]
    fn the_unit_of_a_piece_makes_whole_pages_of_every_layer() {
        for entry in [139_264u64, 75_776, 18_944, 4096, 3000] {
            let unit = 4096 / gcd(entry, 4096);
            assert_eq!((unit * entry) % 4096, 0, "{entry}");
        }
    }
}
