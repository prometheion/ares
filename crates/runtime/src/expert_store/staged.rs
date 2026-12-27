//! Copies between a device and the RAM tier, whichever memory the tier's slot lies in (#568).
//!
//! A slot in memory the device reaches is copied from and to where it lies. One in ordinary
//! memory (`region.rs`) goes through staging slots, which the device always reaches: up, its
//! bytes are copied there by the host first and the slots are free again when the upload has
//! run; down, the device writes them and the host copies them into the slot when the copy has
//! run. These are the staging slots of transit (`transit.rs`), so the tier beyond the devices'
//! memory takes none of it. An upload that finds too few does not start, and the caller asks
//! again, as for a slot in VRAM. What VRAM evicts has to come down now, and a loan of VRAM evicts
//! hundreds at once: between steps such a copy waits for the ones before it.
//!
//! The device's addresses come from `HostRegion::for_device` alone, here and in transit, which
//! refuses ordinary memory.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use ares_weights::Swap;

use super::{ExpertStore, SlotDevice, StoreError, TransitPlan, ram_matrix_bytes};

/// How long a copy down waits for a free staging slot at most: a device that brings none back for
/// so long stands still, and the expert stays in the file alone.
const STAGE_WAIT: Duration = Duration::from_secs(1);

/// The staging slots of a store that needs them for these copies alone, at least: enough for a few
/// promotions between two steps.
const SLOTS: u32 = 16;

/// The staging slots of a store with `transit` whose tier goes on in ordinary memory: what transit
/// has, or as many as these copies need where that is less (`largest`: the bytes of the largest
/// expert). They take at most an eighth of `visible`, the tier's memory that the devices reach;
/// where that is too little there are none for these copies, and the tier ends there.
pub(super) fn staging(transit: &TransitPlan, largest: usize, visible: u64) -> u32 {
    let stage = transit.stage_bytes.max(1);
    let needed = SLOTS.max(2 * largest.div_ceil(stage) as u32);
    match needed > transit.stage_slots && needed as u64 * stage as u64 <= visible / 8 {
        true => needed,
        false => transit.stage_slots,
    }
}

/// The staging slots that copies of the tier's ordinary memory hold.
#[derive(Debug, Default)]
pub(super) struct Staged {
    /// Per device: the uploads on their way, by the mark behind each.
    up: Vec<VecDeque<(u64, Vec<u32>)>>,
    /// The experts on their way down, by layer and expert.
    down: HashMap<(usize, u32), Vec<u32>>,
}

impl Staged {
    pub fn new(devices: usize) -> Self {
        Self { up: vec![VecDeque::new(); devices], down: HashMap::new() }
    }
}

/// A run of an expert's bytes in one staging slot: the matrix, where the run starts in it, its
/// bytes, the staging slot (of those taken) and where the run starts there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    part: usize,
    from: usize,
    len: usize,
    stage: usize,
    at: usize,
}

/// The matrices of `lens` bytes, one behind the other through staging slots of `stage` bytes: an
/// expert of a drafter's layer can be larger than a staging slot.
fn runs(lens: [usize; 3], stage: usize) -> Vec<Run> {
    let (mut out, mut used) = (Vec::with_capacity(4), 0);
    for (part, len) in lens.into_iter().enumerate() {
        let mut from = 0;
        while from < len {
            let (index, at) = (used / stage, used % stage);
            let run = (len - from).min(stage - at);
            out.push(Run { part, from, len: run, stage: index, at });
            from += run;
            used += run;
        }
    }
    out
}

impl<D: SlotDevice> ExpertStore<D> {
    /// The staging slots a copy of an expert of `layer` takes.
    fn stages_of(&self, layer: usize) -> usize {
        let bytes: usize = self.layers[layer].lens.iter().sum();
        bytes.div_ceil(self.transit.stage_bytes().max(1))
    }

    /// Whether staging holds two experts of every layer: what the tier needs to lie in ordinary
    /// memory (an upload may send another expert down first).
    pub(super) fn can_stage(&self) -> bool {
        let slots = self.staging_slots();
        (0..self.layers.len()).all(|layer| 2 * self.stages_of(layer) <= slots)
            && self.transit.stage_bytes() > 0
    }

    /// Where matrix `part` of RAM slot `local` of `layer` lies in the region.
    pub(super) fn ram_offset(&self, layer: usize, local: u32, part: usize) -> usize {
        let pool = self.ram.pool_of[layer];
        self.pieces.layout.slot_at(pool, self.ram.slot(layer, local))
            + self.layers[layer].ram_bases[part]
    }

    /// Whether RAM slot `local` of `layer` lies in ordinary memory.
    fn slot_is_ordinary(&self, layer: usize, local: u32) -> bool {
        self.region.is_ordinary_at(self.ram_offset(layer, local, 0))
    }

    /// Whether `expert` of `layer`, which RAM holds, lies in ordinary memory: its upload costs a
    /// copy into staging too.
    pub(super) fn is_staged(&self, layer: usize, expert: u32) -> bool {
        self.ram.sets[layer].slot(expert).is_some_and(|local| self.slot_is_ordinary(layer, local))
    }

    /// Whether staging has room now for the copies of `expert` of `layer` up, out of RAM, and with
    /// `evicts` of an expert of the layer that goes down for it. Always where all of the tier is
    /// memory the devices reach.
    pub(super) fn stages_free(&self, layer: usize, expert: Option<u32>, evicts: bool) -> bool {
        if self.region.ordinary_bytes() == 0 {
            return true;
        }
        let up = expert.is_some_and(|expert| self.is_staged(layer, expert));
        let copies = usize::from(up) + usize::from(evicts);
        copies * self.stages_of(layer) <= self.transit.stages_left()
    }

    /// Waits until staging has room for the copy of an expert of `layer` down, while copies are on
    /// their way that free some. False when there is none to wait for.
    pub(super) fn wait_for_stages(&mut self, layer: usize) -> Result<bool, StoreError> {
        let begun = Instant::now();
        while !self.stages_free(layer, None, true) {
            let moving =
                !self.staged.down.is_empty() || self.staged.up.iter().any(|q| !q.is_empty());
            if !moving || begun.elapsed() > STAGE_WAIT {
                return Ok(false);
            }
            self.settle_staged()?;
            for device in 0..self.devices.len() {
                self.settle_down(device)?;
            }
            std::thread::yield_now();
        }
        Ok(true)
    }

    /// The address of matrix `part` of RAM slot `local` of `layer`, past the bytes its read began
    /// before it, for a device.
    pub(super) fn device_part(
        &self,
        layer: usize,
        local: u32,
        part: usize,
    ) -> Result<*mut u8, StoreError> {
        let slot = self.ram.slot(layer, local) as usize;
        let skip = self.ram_skip[self.ram.pool_of[layer]][slot][part] as usize;
        let len = ram_matrix_bytes(self.layers[layer].lens[part], self.block);
        let start = self.region.for_device(self.ram_offset(layer, local, part), len)?;
        // SAFETY: inside the slot's read buffer of the part.
        Ok(unsafe { start.add(skip) })
    }

    /// The same for the host, in either memory.
    fn host_part(&self, layer: usize, local: u32, part: usize) -> *mut u8 {
        let slot = self.ram.slot(layer, local) as usize;
        let skip = self.ram_skip[self.ram.pool_of[layer]][slot][part] as usize;
        // SAFETY: as above.
        unsafe { self.ram_part(layer, local, part).add(skip) }
    }

    /// The runs of an expert of `layer` through the staging slots `stages`, with the device's
    /// address of each.
    fn stage_runs(&self, layer: usize, stages: &[u32]) -> Result<Vec<(Run, *mut u8)>, StoreError> {
        runs(self.layers[layer].lens, self.transit.stage_bytes())
            .into_iter()
            .map(|run| {
                let start = self.transit.stage_at(stages[run.stage]);
                Ok((run, self.region.for_device(start + run.at, run.len)?))
            })
            .collect()
    }

    /// Enqueues the upload of the expert in RAM slot `local` of `layer`, which is held, into slot
    /// `slot` of pool `pool` of the layer's device. The caller has seen that staging has room
    /// ([`ExpertStore::stages_free`]).
    pub(super) fn send(
        &mut self,
        layer: usize,
        local: u32,
        (pool, slot): (usize, u32),
    ) -> Result<(), StoreError> {
        let g = self.layers[layer];
        if !self.slot_is_ordinary(layer, local) {
            for part in 0..3 {
                let src = self.device_part(layer, local, part)?;
                // SAFETY: the source is the expert's bytes in its RAM slot, which the hold keeps
                // in place until a mark the caller makes behind this has been passed.
                unsafe {
                    self.devices[g.device].upload(
                        pool,
                        slot,
                        g.offsets[part],
                        src,
                        g.lens[part],
                    )?;
                }
            }
            return Ok(());
        }
        let stages = self.transit.take_stages(self.stages_of(layer))?;
        let begun = Instant::now();
        let runs = self.stage_runs(layer, &stages)?;
        for (run, at) in &runs {
            // SAFETY: the run is inside the expert's matrix in its RAM slot, which is held, and
            // inside a staging slot that was free.
            unsafe {
                let from = self.host_part(layer, local, run.part).add(run.from);
                std::ptr::copy_nonoverlapping(from.cast_const(), *at, run.len);
            }
        }
        if let Some(model) = self.cost_model_mut() {
            model.record_copy(g.expert_bytes(), begun.elapsed());
        }
        for (run, at) in runs {
            let offset = g.offsets[run.part] + run.from as u64;
            // SAFETY: the staging slots stay taken until the mark below has been passed.
            unsafe { self.devices[g.device].upload(pool, slot, offset, at, run.len)? };
        }
        let mark = self.devices[g.device].mark(false)?;
        self.staged.up[g.device].push_back((mark, stages));
        self.stats.staged_uploads += 1;
        Ok(())
    }

    /// Enqueues the copy of the expert in slot `slot` of the VRAM pool of `layer` down into the
    /// RAM slot of `swap`, which is loading. The bytes are there once a mark the caller makes behind
    /// this has been passed and [`ExpertStore::fetched`] was called.
    pub(super) fn fetch(&mut self, layer: usize, swap: Swap, slot: u32) -> Result<(), StoreError> {
        let g = self.layers[layer];
        if !self.slot_is_ordinary(layer, swap.slot) {
            for part in 0..3 {
                let dst = self.device_part(layer, swap.slot, part)?;
                // SAFETY: the destination is this RAM slot's part, loading until the mark has been
                // passed, so nobody else touches it.
                unsafe {
                    self.devices[g.device].download(
                        g.device_pool,
                        slot,
                        g.offsets[part],
                        dst,
                        g.lens[part],
                    )?;
                }
            }
            return Ok(());
        }
        let stages = self.transit.take_stages(self.stages_of(layer))?;
        for (run, at) in self.stage_runs(layer, &stages)? {
            let offset = g.offsets[run.part] + run.from as u64;
            // SAFETY: the staging slots were free and stay taken until `fetched`.
            unsafe {
                self.devices[g.device].download(g.device_pool, slot, offset, at, run.len)?;
            }
        }
        self.staged.down.insert((layer, swap.load), stages);
        Ok(())
    }

    /// The copy down that [`ExpertStore::fetch`] enqueued has run: what came through staging goes
    /// into its RAM slot.
    pub(super) fn fetched(&mut self, layer: usize, swap: Swap) -> Result<(), StoreError> {
        let Some(stages) = self.staged.down.remove(&(layer, swap.load)) else { return Ok(()) };
        for (run, at) in self.stage_runs(layer, &stages)? {
            // SAFETY: the device has written the staging slots, and the RAM slot is loading.
            unsafe {
                let to = self.host_part(layer, swap.slot, run.part).add(run.from);
                std::ptr::copy_nonoverlapping(at.cast_const(), to, run.len);
            }
        }
        self.transit.give_stages(stages);
        Ok(())
    }

    /// Frees the staging slots of the uploads the devices have done.
    pub(super) fn settle_staged(&mut self) -> Result<(), StoreError> {
        for device in 0..self.devices.len() {
            while let Some((mark, _)) = self.staged.up[device].front() {
                if !self.devices[device].passed(*mark)? {
                    break;
                }
                let (_, stages) = self.staged.up[device].pop_front().expect("a front");
                self.transit.give_stages(stages);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device without wide steps has no transit and so no staging of its own (a GTX 1050 Ti): the
    /// tier past its memory needs some.
    #[test]
    fn a_store_without_transit_gets_staging_for_these_copies() {
        let mib = 1usize << 20;
        let transit = |slots| TransitPlan {
            stage_bytes: 2 * mib,
            stage_slots: slots,
            ..TransitPlan::default()
        };
        let visible = 8 << 30;
        assert_eq!(staging(&transit(0), 2 * mib, visible), SLOTS);
        // Two experts of a drafter whose experts are twenty times as large.
        assert_eq!(staging(&transit(0), 40 * mib, visible), 40);
        // Transit has more.
        assert_eq!(staging(&transit(44), 2 * mib, visible), 44);
        // More than an eighth of what the devices reach is not taken for it.
        assert_eq!(staging(&transit(0), 2 * mib, 100 * mib as u64), 0);
    }

    #[test]
    fn an_expert_goes_through_as_many_staging_slots_as_it_fills() {
        let run = |part, from, len, stage, at| Run { part, from, len, stage, at };
        // Three matrices in one slot, one behind the other.
        assert_eq!(
            runs([10, 10, 20], 48),
            [run(0, 0, 10, 0, 0), run(1, 0, 10, 0, 10), run(2, 0, 20, 0, 20)]
        );
        // A drafter's expert, larger than a slot: cut where a slot ends.
        assert_eq!(
            runs([10, 10, 20], 16),
            [
                run(0, 0, 10, 0, 0),
                run(1, 0, 6, 0, 10),
                run(1, 6, 4, 1, 0),
                run(2, 0, 12, 1, 4),
                run(2, 12, 8, 2, 0),
            ]
        );
    }
}
