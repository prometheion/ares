//! VRAM lent by the expert slots: the slots at the end of a device's pool
//! step aside for a while, and their memory holds what a step needs beside
//! them (the scratch of a step wider than the one the model keeps for good).
//!
//! **Which slots.** Always the last slots of the device's pools, the largest
//! first, so a loan of the same size lies at the same addresses every time, and
//! what another device writes into it can be named once. A loan is a piece of
//! each pool it takes (a pool's slots lie in one allocation, the pools apart),
//! so its borrower lays its memory out in pieces ([`ExpertStore::lendable_pieces`]).
//! Those slots belong to
//! several layers and hold whatever was read into them, so they are not taken
//! as they lie: every layer of the pool gives slots in proportion to what it
//! has above the fewest a layer keeps during a loan (a row's picks,
//! [`ExpertStore::scratch_floor`]), each layer gives its coldest,
//! what they held is evicted as any evicted expert is (copied down to RAM when
//! the RAM tier keeps it), and the experts that lie in the lent slots and stay
//! are moved on the device into the slots that were given, whose numbers then
//! change hands (as the RAM tier does when it gives pieces back, `elastic.rs`).
//!
//! **When.** Between steps, once no upload, copy or read touches the device's
//! slots ([`ExpertStore::lend_pieces`] says `None` until then), and the memory
//! is the borrower's when [`ExpertStore::scratch_ready`] says so: the moves and
//! the copies down have run. Given back between steps as well, when nothing
//! the borrower enqueued still uses it ([`ExpertStore::return_scratch`]): the
//! slots go back to the layers that hold their numbers, empty, and fill again
//! the way empty slots do (the promotions of hot experts from RAM at the end
//! of every step, the fill while idle, what a step uploads); the first fill
//! after a loan goes back puts a drafter's layer before the model's, and the
//! first step after a pass waits for that layer (#423).

use std::collections::{HashMap, HashSet};

use super::tier::Move;
use super::{ExpertStore, Serve, SlotDevice, StoreError};

/// Slots of a device's pool that are lent: `slots` slots from `first` on, the
/// last of the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchLoan {
    /// The pool among the device's pools.
    pub pool: usize,
    pub first: u32,
    pub slots: u32,
    /// The bytes from one slot to the next.
    pub stride: u64,
}

impl ScratchLoan {
    /// The bytes the loan holds.
    pub fn bytes(&self) -> u64 {
        u64::from(self.slots) * self.stride
    }
}

/// A loan of a device and the marks of the device's two kinds of work behind
/// which its memory is free.
#[derive(Clone, Debug)]
pub(super) struct LentScratch {
    /// The pieces lent so far, each with the tier's pool of its slots, in the
    /// order of the pools a loan takes; and the bytes asked of each.
    loans: Vec<(ScratchLoan, usize)>,
    asked: Vec<u64>,
    marks: (u64, u64),
    ready: bool,
}

impl LentScratch {
    /// Every piece asked for is lent.
    fn whole(&self) -> bool {
        self.loans.len() == self.asked.iter().filter(|bytes| **bytes > 0).count()
    }
}

impl<D: SlotDevice> ExpertStore<D> {
    /// The fewest slots a layer keeps in VRAM while a loan runs: a row's picks, or the
    /// layer's floor where that is lower. Not the free slots a layer keeps for experts that
    /// arrive before it runs: only a prompt read alone runs on a loan, and the misses of its
    /// wide steps go through transit, not into the tier's slots; the steps that run beside a
    /// loan (a generating sequence's while a prompt read layer by layer is paused, or before
    /// a loan has gone back) upload where a slot their rows did not pick is free and leave the
    /// others to the CPU, as any step on a layer with fewer slots than it picks does, however
    /// many that are (#71). Every slot above that is VRAM a prompt's step can be wider by, and
    /// each step reads again from the file what the tiers do not hold.
    ///
    /// Where every miss is uploaded ([`Serve::Stream`]) nothing could take the misses a layer
    /// has no slot for: it keeps the picks of a step of the most rows.
    ///
    /// A drafter's layer keeps none: its slots are the first a loan takes. Its links leave
    /// out every pick VRAM does not hold, so while a loan holds its slots the model's drafts
    /// pause ([`ExpertStore::drafter_on_loan`]).
    pub fn scratch_floor(&self, layer: usize) -> usize {
        if self.layers[layer].drafter && self.lends_layer(layer) {
            return 0;
        }
        let keeps = match self.serve() {
            Serve::Stream => self.config.max_rows * self.config.top_k,
            Serve::Cpu | Serve::Measured => self.config.top_k,
        };
        (keeps as usize).min(self.vram.floor[layer])
    }

    /// The pools of the tier a loan of `device` takes its slots from, with the
    /// layers each serves: those of the device whose layers can give slots,
    /// the pools of a drafter's layer first (its slots are worth the least
    /// while a prompt is read alone, when no sequence drafts; [`ExpertStore::lends_layer`]),
    /// then the one with the most bytes first.
    pub(super) fn scratch_pools(&self, device: usize) -> Vec<(usize, Vec<usize>)> {
        let pools = &self.vram.pools;
        let mut found: Vec<(usize, Vec<usize>)> = (0..pools.len())
            .filter(|p| pools[*p].place == device)
            .map(|p| {
                let members: Vec<usize> = (0..self.layers.len())
                    .filter(|l| self.vram.pool_of[*l] == p && self.lends_layer(*l))
                    .collect();
                (p, members)
            })
            .filter(|(_, members)| !members.is_empty())
            .collect();
        found.sort_by_key(|(p, members)| {
            let drafter = members.iter().any(|l| self.layers[*l].drafter && self.lends_layer(*l));
            (!drafter, std::cmp::Reverse(pools[*p].stride * u64::from(pools[*p].slots)))
        });
        found
    }

    /// Whether a loan may take slots of `layer`: any of the model's, and a drafter's where
    /// the promotions of hot experts fill its slots again when the loan is back
    /// ([`ExpertStore::return_scratch`]: a store with the CPU half). Without them its links
    /// would find none of its experts until the next fill.
    fn lends_layer(&self, layer: usize) -> bool {
        !self.layers[layer].drafter || self.hybrid.is_some()
    }

    /// Whether a loan of VRAM holds slots of a drafter's layer: the model's drafts pause
    /// while it does, since its links would find none of the layer's experts. Every slot of
    /// such a layer comes back, empty, when the loan goes back
    /// ([`ExpertStore::return_scratch`]).
    pub fn drafter_on_loan(&self) -> bool {
        self.scratch.iter().flatten().any(|lent| {
            lent.loans.iter().any(|(_, pool)| {
                (0..self.layers.len()).any(|l| {
                    self.layers[l].drafter && self.lends_layer(l) && self.vram.pool_of[l] == *pool
                })
            })
        })
    }

    /// Whether promotions of a drafter's layer are on their way into its slots or have
    /// landed and not been entered in its table yet. A loan that goes back fills them first
    /// ([`ExpertStore::return_scratch`]), and the first step after a pass waits for that
    /// layer while the model's layers fill behind it (#423).
    pub fn drafter_filling(&self) -> bool {
        self.hybrid.as_ref().is_some_and(|hybrid| {
            (0..self.layers.len())
                .any(|layer| self.layers[layer].drafter && hybrid.promoting_layer(layer))
        })
    }

    /// The most bytes each pool of `device` can lend, in the order of the
    /// pieces of a loan: whole slots of the pool above the floor of a loan of
    /// each of its layers, and no more than the last slots that have memory
    /// behind them (the tier gives memory back from the low end of a pool,
    /// `vram.rs`).
    pub fn lendable_pieces(&self, device: usize) -> Vec<u64> {
        self.scratch_pools(device)
            .iter()
            .map(|(pool, members)| {
                let spare: usize = members
                    .iter()
                    .map(|l| self.vram.slots(*l).saturating_sub(self.scratch_floor(*l)))
                    .sum();
                let spare = (spare as u64).min(u64::from(self.live_tail(*pool)));
                spare * self.vram.pools[*pool].stride
            })
            .collect()
    }

    /// Where a loan of `pieces` of `device` lies (bytes of each pool, in the
    /// order of [`ExpertStore::lendable_pieces`]), made or not: always the
    /// same slots for the same bytes, a loan per piece that is not empty.
    /// `None` when a pool cannot give its piece.
    pub fn scratch_pieces_at(&self, device: usize, pieces: &[u64]) -> Option<Vec<ScratchLoan>> {
        let pools = self.scratch_pools(device);
        let lendable = self.lendable_pieces(device);
        if pieces.len() > pools.len() || pieces.iter().zip(&lendable).any(|(b, l)| b > l) {
            return None;
        }
        let loans: Vec<ScratchLoan> = pieces
            .iter()
            .zip(&pools)
            .filter(|(bytes, _)| **bytes > 0)
            .map(|(bytes, (tier_pool, members))| {
                let pool = self.vram.pools[*tier_pool];
                let n = bytes.div_ceil(pool.stride) as u32;
                ScratchLoan {
                    pool: self.layers[members[0]].device_pool,
                    first: pool.slots - n,
                    slots: n,
                    stride: pool.stride,
                }
            })
            .collect();
        (!loans.is_empty()).then_some(loans)
    }

    /// Whether `device` has lent VRAM, ready or not.
    pub fn has_scratch(&self, device: usize) -> bool {
        self.scratch.get(device).is_some_and(Option::is_some)
    }

    /// Whether a loan of `device` is under way: lent in part, or lent and its
    /// moves not yet done. The VRAM tier gives nothing back meanwhile
    /// (`vram.rs`); beside a loan that is whole and ready it may.
    pub(super) fn lending(&self, device: usize) -> bool {
        self.scratch
            .get(device)
            .and_then(Option::as_ref)
            .is_some_and(|lent| !lent.whole() || !lent.ready)
    }

    /// The slots of tier pool `pool` that the loan of `device` holds now.
    pub(super) fn lent_slots(&self, device: usize, pool: usize) -> u64 {
        let Some(lent) = self.scratch.get(device).and_then(Option::as_ref) else { return 0 };
        lent.loans.iter().filter(|(_, p)| *p == pool).map(|(loan, _)| u64::from(loan.slots)).sum()
    }

    /// The pieces of the loan of `device`, once it is ready.
    pub fn scratch_loans(&self, device: usize) -> Option<Vec<ScratchLoan>> {
        let lent = self.scratch.get(device)?.as_ref().filter(|l| l.ready)?;
        Some(lent.loans.iter().map(|(loan, _)| *loan).collect())
    }

    /// Whether nothing touches the VRAM slots of `device` now: no expert is
    /// wanted or read, nothing is on its way to or from the device.
    fn vram_quiet(&self, device: usize) -> bool {
        self.wants.is_empty()
            && self.reads.is_empty()
            && self.device_ops[device].iter().all(|ops| ops.is_empty())
            && !self.transit.is_busy()
    }

    /// Lends VRAM of `device`, between steps: `pieces` bytes of its pools, in
    /// the order of [`ExpertStore::lendable_pieces`]; the slots at the end of
    /// each pool leave the layers (see "Large prompt steps on lent VRAM" in
    /// `docs/dev/architecture/flash-next-prompts.md`). `None` while something still touches the
    /// device's slots (poll the store and ask again: the pieces lent so far
    /// stay lent) or when a pool cannot give its piece. A device lends once at
    /// a time; a device that has lent at least `pieces` keeps its loan. The
    /// memory is the caller's when [`ExpertStore::scratch_ready`] says so.
    pub fn lend_pieces(
        &mut self,
        device: usize,
        pieces: &[u64],
    ) -> Result<Option<Vec<ScratchLoan>>, StoreError> {
        if self.in_step {
            return Err(StoreError::Plan("VRAM is lent between steps only".into()));
        }
        let pieces: Vec<u64> = {
            let used = pieces.iter().rposition(|b| *b > 0).map_or(0, |at| at + 1);
            pieces[..used].to_vec()
        };
        if let Some(lent) = self.scratch.get(device).and_then(Option::as_ref) {
            let covers = lent.asked.len() >= pieces.len()
                && pieces.iter().zip(&lent.asked).all(|(want, asked)| want <= asked);
            if !covers {
                return Err(StoreError::Plan(format!(
                    "device {device} has lent {:?} bytes and is asked for {pieces:?}",
                    lent.asked
                )));
            }
            if lent.whole() {
                return Ok(Some(lent.loans.iter().map(|(loan, _)| *loan).collect()));
            }
        }
        let Some(loans) = self.scratch_pieces_at(device, &pieces) else { return Ok(None) };
        if !self.vram_quiet(device) {
            return Ok(None);
        }
        let pools = self.scratch_pools(device);
        // The pools of the pieces that are not empty, in the order of the loans.
        let of: Vec<usize> = (0..pieces.len()).filter(|k| pieces[*k] > 0).collect();
        let done = self.scratch[device].as_ref().map_or(0, |lent| lent.loans.len());
        let asked = match &self.scratch[device] {
            Some(lent) => lent.asked.clone(),
            None => pieces.clone(),
        };
        for (loan, k) in loans.iter().zip(&of).skip(done) {
            let (tier_pool, members) = pools[*k].clone();
            if !self.lend_pool(device, tier_pool, &members, loan.first)? {
                // A slot was busy: the pieces lent so far wait for the next try.
                return Ok(None);
            }
            match &mut self.scratch[device] {
                Some(lent) => lent.loans.push((*loan, tier_pool)),
                None => {
                    self.scratch[device] = Some(LentScratch {
                        loans: vec![(*loan, tier_pool)],
                        asked: asked.clone(),
                        marks: (0, 0),
                        ready: false,
                    });
                }
            }
        }
        let marks = (self.devices[device].mark(false)?, self.devices[device].mark(true)?);
        if let Some(lent) = &mut self.scratch[device] {
            lent.marks = marks;
            lent.ready = false;
        }
        self.stats.scratch_loans += 1;
        Ok(Some(loans))
    }

    /// Lends the slots of `tier_pool` (whose layers are `members`) from
    /// `first` to its end ([`Tier::vacate`](super::tier::Tier::vacate)): every
    /// layer gives its coldest in proportion to what it has above the floor of
    /// a loan, what they held is evicted, and what lies in the lent slots and
    /// stays moves into the slots given. `false` when a slot was busy after
    /// all; nothing is lent then.
    fn lend_pool(
        &mut self,
        device: usize,
        tier_pool: usize,
        members: &[usize],
        first: u32,
    ) -> Result<bool, StoreError> {
        let pool = self.vram.pools[tier_pool];
        let lent: Vec<u32> = (first..pool.slots).collect();
        let floor: Vec<usize> = members.iter().map(|l| self.scratch_floor(*l)).collect();
        // A drafter's layer gives all its slots before the model's layers give any.
        let first: Vec<bool> =
            members.iter().map(|l| self.layers[*l].drafter && self.lends_layer(*l)).collect();
        let before: usize =
            members.iter().zip(&first).filter(|(_, f)| **f).map(|(l, _)| self.vram.slots(*l)).sum();
        let lent = self.vacate_on_device(device, members, &lent, &floor, &first)?;
        let after: usize =
            members.iter().zip(&first).filter(|(_, f)| **f).map(|(l, _)| self.vram.slots(*l)).sum();
        self.stats.drafter_slots_lent += before.saturating_sub(after) as u64;
        Ok(lent)
    }

    /// Takes `slots` of the pool whose layers are `members` on `device` out of
    /// use ([`Tier::vacate`](super::tier::Tier::vacate)): every layer
    /// gives its coldest in proportion to what it has above `floor` (one for
    /// each of `members`), what they held is evicted, what lies in `slots`
    /// and stays moves on the device into the slots given, and the numbers
    /// behind `slots` stay set aside until [`Tier::reopen`](super::tier::Tier::reopen)
    /// brings them back: for a loan of VRAM, and for memory that goes back to
    /// the device (`vram.rs`). The members `first` flags give theirs first. `false`
    /// when a slot was busy after all; nothing is taken then.
    pub(super) fn vacate_on_device(
        &mut self,
        device: usize,
        members: &[usize],
        slots: &[u32],
        floor: &[usize],
        first: &[bool],
    ) -> Result<bool, StoreError> {
        let lent = slots;
        let heat = &self.heat;
        let vacated = self.vram.vacate(members, lent, floor, first, self.step, |l| heat.layer(l));
        // What the slots given held leaves as any evicted expert does.
        for (layer, expert, slot) in vacated.evicted {
            self.evict_vram(layer, expert, slot)?;
        }
        for layer in members {
            self.worth_stale[*layer] = true;
        }
        let Some(moves) = vacated.moves else { return Ok(false) };
        // The experts that lay in the lent slots move on the device.
        let mut held: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
        for Move { layer, number, from, to } in moves {
            let held = held.entry(layer).or_insert_with(|| {
                let set = &self.vram.sets[layer];
                (0..self.heat.layer(layer).len() as u32)
                    .filter_map(|e| set.slot(e).map(|local| (local, e)))
                    .collect()
            });
            if let Some(expert) = held.get(&number).copied() {
                let g = self.layers[layer];
                let parts = [0, 1, 2].map(|part| (g.offsets[part], g.lens[part]));
                self.devices[device].adopt(
                    g.device_pool,
                    from,
                    g.device_pool,
                    to,
                    &parts,
                    layer,
                    expert,
                )?;
                self.stats.scratch_moves += 1;
            }
        }
        // A move wrote its expert's entry on the stream of copies out of slots:
        // what the store writes of the same experts later (an eviction in the
        // next piece that is vacated, an upload) runs behind it, or the older
        // entry would win and name a slot that holds another expert or has no
        // memory any more (seen 2026-11-28 as an illegal address on the device
        // when the tier gave several pieces at the end of one decode step).
        self.devices[device].order()?;
        // The numbers behind the lent slots stay given back until the loan
        // ends, whatever the layers take meanwhile.
        let in_loan: HashSet<u32> = lent.iter().copied().collect();
        for layer in members {
            let locals: Vec<u32> = (0..self.vram.locals(*layer).len() as u32)
                .filter(|local| in_loan.contains(&self.vram.slot(*layer, *local)))
                .collect();
            for local in locals {
                let lent = self.vram.sets[*layer].set_aside(local);
                debug_assert!(lent, "a lent slot of layer {layer} was not given back");
            }
        }
        Ok(true)
    }

    /// Whether the memory of the loan of `device` is the borrower's: the
    /// moves out of its slots and the copies down have run. Polls the device.
    pub fn scratch_ready(&mut self, device: usize) -> Result<bool, StoreError> {
        let Some(lent) = self.scratch.get(device).and_then(Option::as_ref) else {
            return Ok(false);
        };
        if !lent.whole() {
            return Ok(false);
        }
        if !lent.ready {
            let marks = lent.marks;
            let d = &mut self.devices[device];
            let ready = d.passed(marks.0)? && d.passed(marks.1)?;
            if let Some(lent) = &mut self.scratch[device] {
                lent.ready = ready;
            }
            return Ok(ready);
        }
        Ok(true)
    }

    /// Gives the loan of `device` back: its slots go back to the layers that
    /// hold their numbers, empty. Between steps, once nothing the borrower
    /// enqueued uses the memory any more. Promotions fill every returned slot
    /// from RAM at once, a drafter's layer first (#423).
    pub fn return_scratch(&mut self, device: usize) -> Result<(), StoreError> {
        if self.reopen_scratch(device)? && self.hybrid.is_some() {
            self.promote_hot()?;
        }
        Ok(())
    }

    /// Gives the loan of `device` back and queues the promotions of a drafter's layers
    /// alone; [`ExpertStore::promote_after_drafter`] queues the model's once that layer's
    /// bytes and table entries have reached the device (#423). Returns whether the device
    /// held a loan to give back.
    pub fn return_scratch_drafter(&mut self, device: usize) -> Result<bool, StoreError> {
        let returned = self.reopen_scratch(device)?;
        if returned && self.hybrid.is_some() {
            self.promote_drafter_hot()?;
        }
        Ok(returned)
    }

    /// Queues the promotions of the model's layers into the slots a loan gave back, after
    /// a drafter's layer was filled and its entries reached the device (#423).
    pub fn promote_after_drafter(&mut self) -> Result<(), StoreError> {
        if self.hybrid.is_some() {
            self.promote_hot()?;
        }
        Ok(())
    }

    /// Reopens the slots of the loan of `device`, empty; returns whether it held one.
    fn reopen_scratch(&mut self, device: usize) -> Result<bool, StoreError> {
        if self.in_step {
            return Err(StoreError::Plan("VRAM is given back between steps only".into()));
        }
        let Some(lent) = self.scratch.get_mut(device).and_then(Option::take) else {
            return Ok(false);
        };
        for (loan, tier_pool) in lent.loans {
            let back: HashSet<u32> = (loan.first..loan.first + loan.slots).collect();
            for layer in self.vram.reopen(tier_pool, &back) {
                self.worth_stale[layer] = true;
            }
        }
        Ok(true)
    }
}
