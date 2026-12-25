//! Which pages lie in VRAM, for a model that keeps the K and V of a pool page in host memory from
//! some page on ([`Model::far_pages`]): those of the sequences that decode, before those of the
//! conversations that only the prompt cache holds (#245, after Hyperflare's demotion of idle
//! prefixes, `docs/dev/studies/hyperflare-maya-mflashkv.md`).
//!
//! The pool hands out its lowest page first, so without this whoever came first has VRAM: idle
//! conversations kept it, and every later request decoded from pages beyond it. Now a page beyond
//! VRAM of a sequence that decodes takes a free page in VRAM, or changes places with an idle one:
//! the idle ones go in the order the prompt cache gives its pages up, the ends of the oldest texts
//! first. A conversation that goes on gets its pages back the same way. As many pages lie beyond
//! VRAM after a change of places as before it, so it takes no RAM; the idle ones count as the
//! prompt cache's there and are weighed against the experts like any other
//! ([`crate::cache::Cache::weigh`]).
//!
//! **The copies take no longer than what they mend has cost.** Each step of decode rows adds what
//! its reads beyond VRAM cost it, by the prices the load measured ([`Model::far_price`]), and pages
//! move for as much time as has added up, a copy counted at what the last ones took. So a short reply moves nothing for nothing, no step waits
//! longer for copies than for the reads they spare the next ones, and nobody has to guess how long a
//! reply gets.

use std::collections::HashMap;
use std::time::Instant;

use ares_state::PageId;

use super::*;
use crate::exec::{Transfer, TransferKind};

/// What [`Conductor::pages_into_vram`] keeps from step to step.
#[derive(Debug, Default)]
pub(super) struct NearPages {
    /// Seconds the reads beyond VRAM have cost since pages moved last.
    lost: f64,
    /// Seconds a copy of a page took when pages moved last: a wait for the devices is in it, which
    /// the price of the load does not count.
    copy: Option<f64>,
}

impl Conductor {
    /// Whether pages are to move before the planned step (`self.parts`): then the page beyond
    /// VRAM that the first idle one goes to, which finds its room in the RAM limit with the
    /// step's ([`Conductor::make_room`]), when the pool has one.
    pub(super) fn pages_should_move(&mut self) -> Option<Option<PageId>> {
        let (far, price) = (self.model.far_pages()?, self.model.far_price()?);
        let cache = self.cache.as_ref().filter(|cache| cache.moves_pages())?;
        if self.paused.is_some() {
            return None;
        }
        let per_page = self.pool.cells_per_page();
        let lost: f64 = (self.parts.iter())
            .filter(|part| matches!(part.kind, PartKind::Window))
            .filter_map(|part| {
                let a = self.slots[part.slot as usize].as_ref()?;
                let pages = a.cells.pages().iter().take(self.pages_at_rest(part));
                let pages = pages.filter(|page| page.0 >= far.first).count();
                let row = pages as f64 * price.page(a.cells.len(), per_page);
                Some(f64::from(part.rows) * row)
            })
            .sum();
        // Nothing to mend, or no page in VRAM to be had.
        let free = self.pool.lowest_free().is_some_and(|page| page.0 < far.first);
        if lost <= 0.0 || !(free || cache.has_idle_before(&self.pool, far.first)) {
            self.near.lost = 0.0;
            return None;
        }
        self.near.lost += lost;
        let copies = if free { 1.0 } else { 2.0 };
        let pays = self.near.lost >= copies * self.near.copy.unwrap_or(price.copy);
        pays.then(|| self.pool.alloc_from(far.first))
    }

    /// The first pages of the sequence of `part` that no step writes or converts any more. The
    /// commit of the step before runs in the tables of that step, so the pages its rows reached are
    /// not among them, nor those behind them that a device may still hold as newest cells, which
    /// are in VRAM in that form whatever their number.
    fn pages_at_rest(&self, part: &StepPart) -> usize {
        let settle = self.cache.as_ref().map_or(0, Cache::settle_cells);
        let reach = u64::from(self.config.window_rows) + settle;
        let pages = part.from.saturating_sub(reach) / u64::from(self.pool.cells_per_page());
        usize::try_from(pages).unwrap_or(usize::MAX)
    }

    /// Moves pages beyond VRAM of the sequences that decode in the planned step into VRAM, for as
    /// much time as such reads have cost (the module's documentation). `spare` is what
    /// [`Conductor::pages_should_move`] took. Between steps, and before anything of the step's
    /// record is written. `Err` when a device failed.
    pub(super) fn pages_into_vram(&mut self, mut spare: Option<PageId>) -> Result<(), String> {
        let (Some(far), Some(price)) = (self.model.far_pages(), self.model.far_price()) else {
            return Ok(());
        };
        let mut wanted = pages_to_move(&self.slots, &self.parts, |part| self.pages_at_rest(part));
        let Some(cache) = &mut self.cache else { return Ok(()) };
        wanted.retain(|(page, holders)| {
            page.0 >= far.first
                && self.pool.refcount(*page) == holders + u32::from(self.pool.is_cached(*page))
                && !cache.copies_soon(*page)
        });
        let copy = self.near.copy.unwrap_or(price.copy);
        let most = (self.near.lost / (2.0 * copy)) as usize;
        let mut idle = cache.idle_before(&self.pool, far.first, most).into_iter();
        let (mut batch, mut moved, mut emptied) = (Vec::new(), HashMap::new(), Vec::new());
        for (page, _) in wanted {
            let free = self.pool.lowest_free().filter(|free| free.0 < far.first);
            let copies = if free.is_some() { 1.0 } else { 2.0 };
            if self.near.lost < copies * copy {
                break;
            }
            let to = match free {
                Some(_) => self.pool.alloc_from(0).expect("the page is free"),
                None => {
                    let (Some(from), Some(to)) = (idle.next(), spare) else { break };
                    batch.push(moves(from, to));
                    moved.insert(from, to);
                    self.pool.move_holders(from, to);
                    from
                }
            };
            self.near.lost -= copies * copy;
            batch.push(moves(page, to));
            moved.insert(page, to);
            self.pool.move_holders(page, to);
            // The page it left is the next idle one's, or free once the copies have run.
            match free {
                Some(_) => emptied.push(page),
                None => spare = Some(page),
            }
        }
        let begun = Instant::now();
        let ran = batch.is_empty() || self.exec.transfer(&mut batch).is_ok();
        if !ran || batch.iter().any(|transfer| !transfer.ok) {
            return Err("a device did not move pages of K and V".to_owned());
        }
        for page in emptied.into_iter().chain(spare) {
            self.pool.give_back(page);
        }
        // What was not spent is no debt to pay at once later: the pages that are left may be those
        // that cannot move yet.
        self.near.lost = self.near.lost.min(2.0 * copy);
        if !moved.is_empty() {
            let took = begun.elapsed();
            let each = took.as_secs_f64() / batch.len() as f64;
            self.near.copy = Some(each.max(price.copy));
            cache.moved(&moved, took);
            for a in self.slots.iter_mut().flatten() {
                a.cells.rename(&moved);
            }
            let near = |page: &PageId| page.0 < far.first;
            let came = moved.iter().filter(|(from, to)| near(to) && !near(from)).count();
            self.stats.counters.pages_brought_near += came as u64;
        }
        Ok(())
    }
}

/// A transfer of page `from` into page `to`.
fn moves(from: PageId, to: PageId) -> Transfer {
    Transfer {
        kind: TransferKind::PageMove { to: to.0 },
        object: from.0,
        keep_form: true,
        tail: false,
        parts: Vec::new(),
        ok: false,
    }
}

/// The first `reach` pages of every sequence that decodes in `parts`, each once, with the number of
/// running sequences that hold it: those of the shortest first, which read most of each page.
fn pages_to_move(
    slots: &[Option<Active>],
    parts: &[StepPart],
    reach: impl Fn(&StepPart) -> usize,
) -> Vec<(PageId, u32)> {
    let mut holders: HashMap<PageId, u32> = HashMap::new();
    for page in slots.iter().flatten().flat_map(|a| a.cells.holds()) {
        *holders.entry(page).or_default() += 1;
    }
    let mut decoding: Vec<(&Active, &StepPart)> = (parts.iter())
        .filter(|part| matches!(part.kind, PartKind::Window))
        .filter_map(|part| Some((slots[part.slot as usize].as_ref()?, part)))
        .collect();
    decoding.sort_by_key(|(a, _)| a.cells.len());
    let pages = decoding.iter().flat_map(|(a, part)| a.cells.pages().iter().take(reach(part)));
    pages.filter_map(|page| holders.remove(page).map(|count| (*page, count))).collect()
}
