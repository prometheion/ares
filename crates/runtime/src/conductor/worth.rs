//! What the prompt cache's pages in RAM are worth (#211): the pages prompts took back from RAM
//! per step, times what computing a page again costs by the price of a step for prompts, spread over the
//! bytes the cache holds there ([`CacheWorth`]). Told to the engine's RAM books every
//! [`WORTH_EVERY`] steps, where the tier of experts weighs its coldest slots against it
//! ([`crate::PinnedRam::set_cache_worth`]).

use ares_sched::Load;

use super::Conductor;
use crate::worth::CacheWorth;

/// Steps between two measurements of the prompt cache's worth.
pub(super) const WORTH_EVERY: u64 = 64;

/// The cache's reads from RAM at the last measurement, and the steps since.
#[derive(Default)]
pub(super) struct CacheTally {
    steps: u64,
    read: u64,
}

impl Conductor {
    /// Counts a step that ran, and every [`WORTH_EVERY`] steps tells the RAM books what a byte
    /// of the prompt cache in RAM spared a step since the last time.
    pub(super) fn tally_cache_worth(&mut self) {
        self.cache_tally.steps += 1;
        if self.cache_tally.steps < WORTH_EVERY {
            return;
        }
        let Some(cache) = &self.cache else { return };
        let counters = cache.ram_counters();
        let page = self.config.cells_per_page;
        // A page is computed again by a step for prompts.
        let recompute = self.prompt_prices.ms(Load::chunk(0, page)).unwrap_or(0.0) / 1e3;
        let worth = CacheWorth {
            hits_per_step: counters.pages_read.saturating_sub(self.cache_tally.read) as f64
                / self.cache_tally.steps as f64,
            recompute,
            bytes: counters.bytes,
        };
        self.cache_tally = CacheTally { steps: 0, read: counters.pages_read };
        if let Some(books) = cache.books() {
            books.set_cache_worth(worth.per_byte());
        }
    }
}
