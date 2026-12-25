//! The far pools of a model's parts as its steps use them, the same for both pipelines: which
//! pool pages are in use (named by a step's tables, or brought in by a transfer of the prompt
//! cache), and the pieces of every part's pool locked for them before each step and given back
//! when no page in use lies in them ([`FarPools::lock`]). Page-locked memory changes here, on
//! the conductor's thread while no step runs, never inside a step (see "Host memory" in
//! `docs/dev/architecture/host-memory.md`).
//!
//! What gives page-locked memory back to the K and V of running sequences when they need more
//! is the pipeline's ([`Yield`]): the tier of experts of a mixture, which gives what its
//! allowance no longer holds; nothing on a dense model ([`NoTier`]). What the limit then still
//! lacks is the prompt cache's to give, which the conductor asks of it
//! ([`ares_runtime::Model::make_room`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use ares_core::units::Bytes;
use ares_runtime::{ModelError, PinnedRam, RecordView};

use super::{FarPool, slot_beside};
use crate::blocks::{PAGE_ENTRY, invalid};

/// How long the conductor tries before a step to make room in the RAM limit for the K and V
/// beyond VRAM that the step names.
pub(crate) const FAR_WAIT: Duration = Duration::from_secs(10);

/// How long a try waits when nothing gives memory back but the machine itself (another model's
/// tier in the same limit, checkpoints swept): a dense model's.
const NO_TIER_WAIT: Duration = Duration::from_millis(20);

/// What gives page-locked memory back above the K and V of running sequences when they need
/// more ([`FarPools::lock`]).
pub(crate) trait Yield {
    /// The RAM limit lacks room for the K and V the step names: give what the allowance no
    /// longer holds (waiting a little for what is on its way). `waits` says whether the caller
    /// tries again after this (its wait has not passed): a yield with nothing of its own to give
    /// paces those tries, and returns at once where there is none ([`FarPools::make_room`]).
    /// `short` is what the pieces still lack: a yield that may give past its allowance gives
    /// that (#258). Returns whether nothing more comes from it: it holds no more than its
    /// allowance, or has nothing left it can give.
    fn give(&mut self, ram: &PinnedRam, short: u64, waits: bool) -> Result<bool, ModelError>;

    /// The K and V found their room and grew: what is above its allowance now (the room they
    /// took may have been the prompt cache's floor) goes, without waiting.
    fn grown(&mut self, ram: &PinnedRam) -> Result<(), ModelError>;
}

/// A model with nothing above the K and V that gives way to them (a dense model): what the limit
/// lacks is the prompt cache's to give.
pub(crate) struct NoTier;

impl Yield for NoTier {
    fn give(&mut self, _ram: &PinnedRam, _short: u64, waits: bool) -> Result<bool, ModelError> {
        // Only the machine gives memory back here; a try that is not followed by another has
        // nothing to wait for (review 3: `make_room` asks again after the prompt cache gave way).
        if waits {
            std::thread::sleep(NO_TIER_WAIT);
        }
        Ok(true)
    }

    fn grown(&mut self, _ram: &PinnedRam) -> Result<(), ModelError> {
        Ok(())
    }
}

/// The far pools of a model's parts (`blocks/far.rs`), what of them is in use, and the engine's
/// RAM, which books them.
#[derive(Default)]
pub(crate) struct FarPools {
    pools: Mutex<Vec<Arc<Mutex<FarPool>>>>,
    ram: OnceLock<PinnedRam>,
    /// The far slots the pieces cover now: a flag per slot, as the last lock left them.
    far_live: Mutex<Vec<bool>>,
    /// Per pool page: the tables name it or a transfer brought it in, and the pool has not freed
    /// it since.
    pages_live: Mutex<Vec<bool>>,
    /// The number of the last step [`FarPools::before_step`] prepared, plus one: a step that
    /// begins without it would read far pages whose pieces nobody locked.
    prepared: AtomicU64,
}

impl std::fmt::Debug for FarPools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FarPools").field("pools", &self.pools().len()).finish_non_exhaustive()
    }
}

impl FarPools {
    /// The pools of a model whose parts opened them all at once, booked in `ram`.
    pub(crate) fn new(pools: Vec<Arc<Mutex<FarPool>>>, ram: PinnedRam) -> Self {
        let this = Self { pools: Mutex::new(pools), ..Self::default() };
        let _ = this.ram.set(ram);
        this
    }

    /// Adds the pool a part opened in `ram` (the engine's: every part books in the same).
    pub(crate) fn add(&self, pool: FarPool, ram: &PinnedRam) {
        let _ = self.ram.set(ram.clone());
        self.pools.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::new(Mutex::new(pool)));
    }

    fn pools(&self) -> MutexGuard<'_, Vec<Arc<Mutex<FarPool>>>> {
        self.pools.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether no part keeps K and V beyond VRAM.
    pub(crate) fn is_empty(&self) -> bool {
        self.pools().is_empty()
    }

    /// The first page whose K and V are far, the same in every pool; `None` without pools.
    pub(crate) fn near(&self) -> Option<u32> {
        self.pools().first().map(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()).near())
    }

    /// The step of `record` is about to be handed to the devices (on the conductor's thread,
    /// while no step runs): the pools lock the pieces of the far pages the step's tables name
    /// and give back the others, `tier` giving way where the limit lacks room
    /// ([`FarPools::lock`]). An error where the limit has no room for them after
    /// [`FAR_WAIT`].
    pub(crate) fn before_step(
        &self,
        record: &RecordView<'_>,
        tier: &mut dyn Yield,
    ) -> Result<(), ModelError> {
        if let Some(near) = self.near() {
            let live = {
                let mut pages = self.pages_live.lock().unwrap_or_else(|e| e.into_inner());
                for i in 0..record.freed() {
                    if let Some(live) = pages.get_mut(record.freed_page(i) as usize) {
                        *live = false;
                    }
                }
                for k in 0..record.entries() {
                    mark_live(&mut pages, record.entry(k) & !PAGE_ENTRY);
                }
                pages.get(near as usize..).unwrap_or(&[]).to_vec()
            };
            if let Some(short) = self.lock(&live, FAR_WAIT, tier)? {
                let who = self.ram.get().map_or_else(String::new, PinnedRam::who_holds);
                return Err(invalid(format!(
                    "the RAM limit has no room for {} more of K and V beyond VRAM: {who}",
                    Bytes(short),
                )));
            }
        }
        self.prepared.store(u64::from(record.step()) + 1, Ordering::Release);
        Ok(())
    }

    /// Whether the step a driver knows as `step` (the record's step plus one) was prepared by
    /// [`FarPools::before_step`], or no part keeps K and V beyond VRAM.
    pub(crate) fn prepared(&self, step: u64) -> bool {
        self.is_empty() || self.prepared.load(Ordering::Acquire) == step
    }

    /// The K and V beyond VRAM of the pool pages `live` (a flag per pool page) are about to be
    /// in use: the pieces of the far pools they lie in are locked and the others given back,
    /// `tier` giving way where the limit lacks room. Returns the bytes the RAM limit still lacks
    /// (0: room enough), at once (the conductor makes the prompt cache give way and asks again,
    /// [`ares_runtime::Model::make_room`]). The pages in use from now on are those of `live`,
    /// as a record's tables would name them.
    pub(crate) fn make_room(&self, live: &[bool], tier: &mut dyn Yield) -> Result<u64, ModelError> {
        let Some(near) = self.near() else { return Ok(0) };
        let far = {
            let mut pages = self.pages_live.lock().unwrap_or_else(|e| e.into_inner());
            pages.clear();
            pages.extend_from_slice(live);
            pages.get(near as usize..).unwrap_or(&[]).to_vec()
        };
        Ok(self.lock(&far, Duration::ZERO, tier)?.unwrap_or(0))
    }

    /// The first of the pool pages `free` that lies, in every pool, in a piece that holds a page in
    /// use as the last lock left them: it comes into use without a lock
    /// ([`ares_runtime::Model::far_page_beside`]).
    pub(crate) fn page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        let near = self.near()?;
        let pools = self.pools();
        let live = self.far_live.lock().unwrap_or_else(|e| e.into_inner());
        let pools: Vec<(u32, usize)> = (pools.iter())
            .map(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()))
            .map(|pool| (pool.piece_slots, pool.pieces.len()))
            .collect();
        let slots = free.filter_map(|page| page.checked_sub(near));
        slot_beside(slots, &live, &pools).map(|slot| near + slot)
    }

    /// Pool page `page` came in by a transfer: it is in use from now on, before a step's tables
    /// name it, and the piece of the far pool it lies in is not given back.
    pub(crate) fn page_came_in(&self, page: u32) {
        if !self.is_empty() {
            mark_live(&mut self.pages_live.lock().unwrap_or_else(|e| e.into_inner()), page);
        }
    }

    /// The far slots the pages in use reach (as the last step was prepared): one past the last
    /// that is in use, 0 when none is.
    pub(crate) fn reach(&self) -> u32 {
        let far_live = self.far_live.lock().unwrap_or_else(|e| e.into_inner());
        far_live.iter().rposition(|l| *l).map_or(0, |s| s as u32 + 1)
    }

    /// Locks the pieces of every far pool that hold far pages in use (`live`, a flag per far
    /// slot) and gives back the others, between steps. Where the limit lacks room, `tier` gives
    /// what its allowance no longer holds (a running sequence's K and V rank above it, see "Host
    /// memory" in `docs/dev/architecture/host-memory.md`); what the prompt cache holds beyond
    /// its allowance is the conductor's to give. Once all is locked, `tier` gives what is above
    /// its allowance too: the K and V may have taken room that was free for the prompt cache's
    /// floor. Returns the bytes the limit still lacks once `tier` has nothing more to give and
    /// `wait` has passed (or [`FAR_WAIT`] in all), `None` when all is locked.
    fn lock(
        &self,
        live: &[bool],
        wait: Duration,
        tier: &mut dyn Yield,
    ) -> Result<Option<u64>, ModelError> {
        let pools = self.pools();
        let Some(ram) = self.ram.get().filter(|_| !pools.is_empty()) else { return Ok(None) };
        let mut last = self.far_live.lock().unwrap_or_else(|e| e.into_inner());
        if last.as_slice() == live {
            return Ok(None);
        }
        let mut pools: Vec<_> =
            pools.iter().map(|p| p.lock().unwrap_or_else(|e| e.into_inner())).collect();
        let wanted: Vec<Vec<bool>> = pools.iter().map(|p| p.wanted(live)).collect();
        // What holds no page in use goes back first; what the pages need is locked in every
        // pool.
        for (pool, wanted) in pools.iter_mut().zip(&wanted) {
            pool.release_unwanted(wanted)?;
        }
        let bytes: u64 = pools.iter().zip(&wanted).map(|(p, w)| p.bytes_of(w)).sum();
        let locked: u64 = pools.iter().map(|p| p.locked()).sum();
        ram.set_context_target(bytes.max(locked));
        let started = Instant::now();
        loop {
            let short = pools
                .iter_mut()
                .zip(&wanted)
                .find_map(|(pool, wanted)| pool.lock_wanted(wanted).err());
            match short {
                None => break,
                Some(Err(error)) => return Err(error),
                Some(Ok(short)) => {
                    // What is above its allowance gives way; it tries again what it found busy
                    // before. Nothing more coming from it, what the limit lacks is the prompt
                    // cache's to give (the conductor's), or no one's.
                    let settled = tier.give(ram, short.0, started.elapsed() < wait)?;
                    ram.sweep_checkpoints();
                    if (settled && started.elapsed() >= wait) || started.elapsed() > FAR_WAIT {
                        ram.set_context_target(pools.iter().map(|p| p.locked()).sum());
                        return Ok(Some(short.0));
                    }
                }
            }
        }
        let now: u64 = pools.iter().map(|p| p.locked()).sum();
        ram.set_context_target(now);
        if now > locked {
            tier.grown(ram)?;
        }
        last.clear();
        last.extend_from_slice(live);
        Ok(None)
    }
}

/// Marks pool page `page` in use in `pages`, a flag per page.
fn mark_live(pages: &mut Vec<bool>, page: u32) {
    if pages.len() <= page as usize {
        pages.resize(page as usize + 1, false);
    }
    pages[page as usize] = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model whose parts keep every page's K and V in VRAM (no pool) has every step prepared,
    /// lacks no room and reaches no far slot, whatever pages are in use; one with pools has a
    /// step prepared only once `before_step` saw it.
    #[test]
    fn a_model_without_far_pools_needs_nothing_before_a_step() {
        let pools = FarPools::default();
        assert!(pools.is_empty());
        assert_eq!(pools.near(), None);
        assert!(pools.prepared(0) && pools.prepared(7));
        assert_eq!(pools.make_room(&[true, true, false], &mut NoTier).unwrap(), 0);
        pools.page_came_in(5);
        assert_eq!(pools.reach(), 0);
        assert!(pools.pages_live.lock().unwrap().is_empty(), "no pages are followed");
    }

    /// Review 3: a dense model's yield paces the tries of a step that waits for memory, and
    /// answers at once a try with no other after it (`make_room`, which the conductor calls
    /// again after each give of the prompt cache).
    #[test]
    fn no_tier_waits_only_for_a_try_that_follows() {
        let ram = PinnedRam::new(0);
        let started = Instant::now();
        assert!(NoTier.give(&ram, 0, false).unwrap());
        assert!(started.elapsed() < NO_TIER_WAIT, "{:?}", started.elapsed());
        let started = Instant::now();
        assert!(NoTier.give(&ram, 0, true).unwrap());
        assert!(started.elapsed() >= NO_TIER_WAIT, "{:?}", started.elapsed());
    }
}
