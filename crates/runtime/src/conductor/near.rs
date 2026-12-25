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
//! VRAM after a change of places as before it, and the one free page there that it needs lies
//! beside pages in use ([`Model::far_page_beside`]), so it takes no RAM; the idle ones count as the
//! prompt cache's there and are weighed against the experts like any other
//! ([`crate::cache::Cache::weigh`]).
//!
//! **The copies take no longer than what they mend has cost.** Each step of decode rows adds what
//! its reads beyond VRAM cost it, by the prices the load measured ([`Model::far_price`]), and pages
//! move for as much time as has added up, a copy counted at what the last ones took. So a short
//! reply moves nothing for nothing, no step waits longer for copies than for the reads they spare
//! the next ones, and nobody has to guess how long a reply gets.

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
    /// the price of the load does not count. 0 before the first.
    copy: f64,
}

impl Conductor {
    /// Counts what the planned step (`self.parts`) loses to its reads beyond VRAM, and returns the
    /// first page there and the seconds a copy takes once pages are to move before the step.
    fn pages_should_move(&mut self) -> Option<(u32, f64)> {
        let (far, price) = (self.model.far_pages()?, self.model.far_price()?);
        let cache = self.cache.as_ref().filter(|cache| cache.moves_pages())?;
        if self.paused.is_some() || cache.copies_pages() {
            return None;
        }
        let per_page = self.pool.cells_per_page();
        self.near.lost += (self.parts.iter())
            .filter(|part| matches!(part.kind, PartKind::Window))
            .filter_map(|part| {
                let a = self.slots[part.slot as usize].as_ref()?;
                let pages = a.cells.pages().iter().take(self.pages_at_rest(part));
                let pages = pages.filter(|page| page.0 >= far.first).count();
                let row = pages as f64 * price.page(a.cells.len(), per_page);
                Some(f64::from(part.rows) * row)
            })
            .sum::<f64>();
        let copy = self.near.copy.max(price.copy);
        let free = self.near_page_is_free(far.first);
        if self.near.lost <= 0.0 || self.near.lost < if free { copy } else { 2.0 * copy } {
            return None;
        }
        // No page in VRAM to be had: nothing is owed for these steps later.
        if !(free || cache.has_idle_before(&self.pool, far.first)) {
            self.near.lost = 0.0;
            return None;
        }
        Some((far.first, copy))
    }

    /// Whether one of the pages before `first` is free.
    fn near_page_is_free(&self, first: u32) -> bool {
        self.pool.lowest_free().is_some_and(|page| page.0 < first)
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
    /// much time as such reads have cost (the module's documentation). Between steps, once the
    /// pages in use have their room in the RAM limit ([`Conductor::make_room`]), and before
    /// anything of the step's record is written. `Err` when a device failed.
    pub(super) fn pages_into_vram(&mut self) -> Result<(), String> {
        let Some((first, copy)) = self.pages_should_move() else { return Ok(()) };
        let mut wanted = pages_to_move(&self.slots, &self.parts, |part| self.pages_at_rest(part));
        // A change of places needs one free page. A full pool gives up the page that the next
        // growth of a sequence takes anyway.
        if self.pool.free_pages() == 0 {
            self.evict(1);
        }
        let Some(cache) = &mut self.cache else { return Ok(()) };
        cache.settle_leaving(&mut self.pool, &mut *self.exec);
        wanted.retain(|(page, holders)| {
            page.0 >= first
                && self.pool.refcount(*page) == holders + u32::from(self.pool.is_cached(*page))
        });
        let beside = self.model.far_page_beside(&mut self.pool.free_from(first).map(|page| page.0));
        let mut spare = beside.and_then(|page| self.pool.alloc_from(page));
        let most = spare.map_or(0, |_| (self.near.lost / (2.0 * copy)) as usize);
        let mut idle = cache.idle_before(&self.pool, first, most).into_iter();
        let (mut batch, mut moved, mut emptied) = (Vec::new(), HashMap::new(), Vec::new());
        for (page, _) in wanted {
            let free = self.pool.lowest_free().filter(|free| free.0 < first);
            let copies = if free.is_some() { 1.0 } else { 2.0 };
            if self.near.lost < copies * copy {
                break;
            }
            let to = match free {
                Some(_) => self.pool.alloc_from(0).expect("the page is free"),
                None => {
                    let (Some(to), Some(from)) = (spare, idle.next()) else { break };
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
        // that cannot move yet. Nor is a try that found nothing made again at the next step.
        self.near.lost = if moved.is_empty() { 0.0 } else { self.near.lost.min(2.0 * copy) };
        if !moved.is_empty() {
            let took = begun.elapsed();
            self.near.copy = took.as_secs_f64() / batch.len() as f64;
            cache.moved(&moved, took);
            for a in self.slots.iter_mut().flatten() {
                a.cells.rename(&moved);
            }
            let near = |page: &PageId| page.0 < first;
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
