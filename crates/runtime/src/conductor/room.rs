//! Room in the RAM limit for the K and V beyond VRAM that the pages in use
//! need, made before a step is written (see "Host memory" in
//! `docs/dev/architecture/host-memory.md`): the tier of experts gives what its
//! allowance no longer holds (the model does that), the prompt cache gives up
//! what it holds, the tier gives past its allowance (#258), and when nothing
//! more can go one request ends with an error that says so, while the others
//! go on. The checkpoints of the step keep to
//! the room that is left for their places, and a restore whose place has none
//! gets it the same way: past the tier's allowance, else its request ends.

use ares_core::units::Bytes;
use ares_state::PageId;

use super::*;
use crate::ram::{Lacking, PinnedRam};

/// How often the room for the step's places is looked for when somebody takes it before they are
/// locked. After that the hand-over says what the memory lacks.
const LOOKS: u32 = 8;

/// What lacked room for `short` bytes of memory the devices reach, and what the operator can do
/// about it ([`PinnedRam::lacking`]); the limit's texts where the engine keeps no books.
fn lacking(ram: Option<PinnedRam>, short: u64) -> Lacking {
    ram.map_or(
        Lacking {
            what: "the engine's RAM limit (--ram)",
            advice: "start the server with more --ram",
        },
        |ram| ram.lacking(short),
    )
}

impl Conductor {
    /// Makes room for the K and V beyond VRAM of the pages in use once the
    /// planned step (`self.parts`) has run, before its record is written. A
    /// request that finds none ends ([`EngineError::NoMemory`]) and leaves the
    /// step. The step's checkpoints then keep to the room the limit leaves for
    /// their places ([`crate::cache::Cache::fit_saves`]). `Err` only when the
    /// model failed.
    pub(super) fn make_room(&mut self) -> Result<(), String> {
        self.make_far_room()?;
        // What the K and V took may be the room the step's places lock.
        self.make_places_room()
    }

    /// The places of the prompt cache's floor find room in the limit, before what comes back from
    /// the drive or a step asks for one: the tier of experts gives what it holds of it. The tier
    /// does not take that room, but it is left above its allowance when the K and V of running
    /// sequences took the floor's and gave it back. Until 2026-12-24 nobody asked it: at `--ram
    /// 8G` Flash-Next's cache had no place at all then, a checkpoint that the drive had found none,
    /// and each turn of a conversation of 96 000 tokens replayed all of it.
    pub(super) fn keep_the_floor(&mut self) -> Result<(), String> {
        match self.cache.as_ref().map_or(0, Cache::floor_lacks) {
            0 => Ok(()),
            lacks => self.model.make_room_for_places(lacks).map_err(|e| e.to_string()),
        }
    }

    /// The checkpoints of the step keep to the room the limit leaves for their places
    /// ([`crate::cache::Cache::fit_saves`]). A save that a restore of the step reads stays (a
    /// follow-up turn resumes from the state its conversation's last turn saves with the same
    /// record): when its place has no room, the tier of experts gives past its allowance
    /// ([`Model::make_room_for_places`]), and when that is not enough the request that restores
    /// ends while the others go on. Until 2026-12-16 the step's lock of the place failed the
    /// engine instead, and the model was taken down (the 35B at `--ram 10G`, a 64K follow-up:
    /// "the checkpoint places of the step: ... no room for 63.1 MiB more of checkpoints").
    ///
    /// The places are locked here, right after the look: the tier of experts and the machine's
    /// watcher change the books meanwhile. Until 2026-12-24 the step's hand-over locked them, and
    /// when the room had gone in between the engine failed and the model was taken down
    /// (Flash-Next at `--ram 8G` with `--cache`).
    fn make_places_room(&mut self) -> Result<(), String> {
        let mut past = false;
        let mut looks = LOOKS;
        loop {
            let Some(cache) = &mut self.cache else { return Ok(()) };
            self.stats.counters.checkpoints_dropped += u64::from(cache.fit_saves(&mut self.inner));
            let Some((short, slot)) = cache.places_short() else {
                looks -= 1;
                if cache.hold_saves() || looks == 0 {
                    return Ok(());
                }
                continue;
            };
            if !past {
                past = true;
                self.model.make_room_for_places(short).map_err(|e| e.to_string())?;
                continue;
            }
            // Nothing a restore reads lacks room: what is left is no request's to give.
            let Some(slot) = slot else { return Ok(()) };
            past = false;
            let Lacking { what, advice } = lacking(self.exec.ram(), short);
            let message = format!(
                "{what} had no room for {} more of the checkpoint this request resumes from, with \
                 the prompt cache given up and the tier of experts as small as it goes ({}); the \
                 request ended and the model serves on: send it again later, or {advice}",
                Bytes(short),
                self.exec.ram().map_or_else(String::new, |ram| ram.who_holds())
            );
            self.end_for_memory(slot, message);
        }
    }

    /// The K and V beyond VRAM of [`Conductor::make_room`].
    fn make_far_room(&mut self) -> Result<(), String> {
        let Some(far) = self.model.far_pages() else { return Ok(()) };
        // Whether the model's elastic users give past their allowances: once the prompt cache
        // has nothing more to give now.
        let mut past = false;
        loop {
            let live: Vec<bool> =
                (0..self.pool.capacity()).map(|p| self.pool.refcount(PageId(p)) > 0).collect();
            let short = match past {
                false => self.model.make_room(&live),
                true => self.model.make_room_past_allowances(&live),
            }
            .map_err(|e| e.to_string())?;
            if short == 0 {
                return Ok(());
            }
            if !past {
                if let Some(cache) = &mut self.cache {
                    let (dropped, gone) = cache.give_way(&mut self.pool, &mut *self.exec, short);
                    self.stats.counters.checkpoints_dropped += u64::from(dropped);
                    if gone || cache.runs_give_way(&mut self.pool) {
                        continue;
                    }
                }
                // The allowances leave the prompt cache its floor, and what it holds above
                // that may not go now (a place in a transfer, say): the tier of experts gives
                // past its allowance before a request ends. Without this a request of 338K
                // tokens on the 35B ended with 507 for 1.1 MiB while the tier held 14.4 GiB
                // above a floor of 48.6 MiB (#258).
                past = true;
                continue;
            }
            past = false;
            // Nothing more can go: a request ends, the one that holds the most
            // pages beyond VRAM of the step's prompts, else of the step, else of
            // all that run.
            let parts = &self.parts;
            let victim = (self.slots.iter().enumerate())
                .filter_map(|(slot, a)| {
                    let a = a.as_ref()?;
                    let part = parts.iter().find(|p| p.slot as usize == slot);
                    let prompt = part.is_some_and(|p| matches!(p.kind, PartKind::Prefill { .. }));
                    let pages = a.cells.pages().iter().filter(|p| p.0 >= far.first).count();
                    Some((prompt, part.is_some(), pages, slot as u32))
                })
                .max();
            let Some((.., slot)) = victim else {
                return Err(format!(
                    "the RAM limit has no room for {} more of K and V beyond VRAM and no request \
                     holds any: {}",
                    Bytes(short),
                    self.exec.ram().map_or_else(String::new, |ram| ram.who_holds())
                ));
            };
            let Lacking { what, advice } = lacking(self.exec.ram(), short);
            let message = format!(
                "{what} had no room for {} more of this request's K and V beyond VRAM, with the \
                 prompt cache given up and the tier of experts as small as it goes ({}); the \
                 request ended and the model serves on: send it again later, shorter, or {advice}",
                Bytes(short),
                self.exec.ram().map_or_else(String::new, |ram| ram.who_holds())
            );
            self.end_for_memory(slot, message);
        }
    }

    /// Drops planned step parts whose slot no longer holds the same sequence
    /// (a request ended, or a decision cascade ended its siblings), and
    /// releases their inner saves and due positions.
    pub(super) fn prune_retired_parts(&mut self) {
        let keep: Vec<bool> = self
            .parts
            .iter()
            .map(|part| self.slots[part.slot as usize].as_ref().is_some_and(|a| a.seq == part.seq))
            .collect();
        if keep.iter().all(|&keep| keep) {
            return;
        }
        let mut at = 0;
        self.parts.retain(|_| {
            let kept = keep[at];
            at += 1;
            kept
        });
        let slots: Vec<u32> = self.parts.iter().map(|part| part.slot).collect();
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.inner)
            .into_iter()
            .partition(|save| !slots.contains(&save.slot));
        self.inner = kept;
        self.release_inner(gone);
        self.inner_due.retain(|(slot, _)| slots.contains(slot));
    }

    /// Whether the planned step is one the model takes: a step wider than its
    /// own rows borrows memory for its time, which only a prompt read alone
    /// gets, and none while another step is paused (the planner keeps to that;
    /// a model that reads such a step layer by layer refuses any other, and its
    /// refusal on the devices would fail the engine). A step that is not ends
    /// its requests with an error, and the engine goes on.
    pub(super) fn step_is_taken(&mut self) -> bool {
        self.prune_retired_parts();
        let rows: u32 = self.parts.iter().map(|p| p.rows).sum();
        let own = self.model.own_rows().min(self.max_rows);
        let paused = self.paused.is_some_and(|p| self.parts.iter().any(|q| q.slot != p.slot));
        if rows <= own || (self.parts.len() == 1 && !paused) {
            return true;
        }
        let message = format!(
            "a step of {rows} rows for {} sequences{} was planned, wider than the {own} rows \
             of a step that holds more than one prompt: the requests of the step end",
            self.parts.len(),
            if paused { " beside a paused step" } else { "" }
        );
        for slot in self.parts.iter().map(|p| p.slot).collect::<Vec<_>>() {
            if let Some(a) = &self.slots[slot as usize] {
                let _ = a.sink.send(Event::Error(EngineError::Internal(message.clone())));
            }
            self.retire_with(slot, FinishReason::Cancelled, false);
        }
        let saves = std::mem::take(&mut self.inner);
        self.release_inner(saves);
        self.inner_due.clear();
        self.parts.clear();
        false
    }

    /// Ends the request in `slot` with `message`, for lack of memory: it leaves
    /// the planned step and keeps nothing in the cache. A restore queued for it
    /// goes too: the record would write a state into a slot no sequence holds,
    /// and the save it reads may then be given up.
    fn end_for_memory(&mut self, slot: u32, message: String) {
        if let Some(a) = &self.slots[slot as usize] {
            let _ = a.sink.send(Event::Error(EngineError::NoMemory(message)));
        }
        if let Some(cache) = &mut self.cache {
            cache.cancel_restore(slot);
        }
        self.stats.counters.requests_no_memory += 1;
        self.retire_with(slot, FinishReason::Cancelled, false);
        self.prune_retired_parts();
    }
}
