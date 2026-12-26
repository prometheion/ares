//! Misses read by the device where they lie in RAM (#219).
//!
//! A device whose link is fast enough reads the experts of the RAM tier in place: the tier's
//! memory is page-locked and mapped for the devices at its host addresses, and the decode
//! kernels read an expert that has no VRAM slot from there when its record is published in the
//! layer's table of experts in RAM (`ares_cuda::FarExpert`), beside the slot table. Such a miss
//! needs no upload and no job of the CPU; where its record was published before the step, the
//! kernels wait for nothing the host does. The host is still in the step: every layer's route
//! record goes to it, and its lead over them is bounded (`LEAD_LAYERS` of the model's flow), so
//! the step cannot be captured as a graph as it is. Strata's engine serves its misses so (its
//! q4_lite tier: a pointer per expert into VRAM or into pinned host memory that the kernels
//! read over PCIe), which is the design this follows.
//!
//! **What is published.** Between the steps ([`ExpertStore::begin_step`]) every expert of such
//! a layer that the RAM tier holds and VRAM does not is published, and a published expert that
//! VRAM now holds is withdrawn; a record of an expert that VRAM holds is never needed, as the
//! kernels read the slot first. A published expert is held in its RAM slot
//! ([`ares_weights::SlotSet::hold`]): no read, fill or giving back evicts it, so its bytes stay
//! where its record says while a kernel may read them. So that the reads a step waits for find
//! room, every layer keeps [`Far::reserve`] slots that no hold keeps: where it has fewer, the
//! coldest published experts are withdrawn.
//!
//! **In a step.** A pick that VRAM does not hold is read in place where it is published. One
//! that the RAM tier holds without a record (withdrawn for room, or arrived in the step) is
//! published at once, behind the uploads and entries the step may wait for; one that is on its
//! way or only in the file is read and published when its bytes are in RAM. These need the
//! host: the route record goes to it, and the kernels wait on the device for the record as for
//! a slot. Only the misses already published when the step begins are read with no host at
//! all. The store keeps the rule of the host share: an expert the CPU claimed for the step at
//! a layer is not published before the step has passed the layer.
//!
//! **Room in a step.** A pick read in place keeps its RAM slot to the step's end, and a step of
//! several rows can pick more experts outside the records than the reserve leaves room for.
//! Then the records of experts the layer did not pick give way at its route record (no kernel
//! of the step reads them). Where a layer's picks need more records than it has RAM slots, it
//! holds records in all of them but one, and a pick beyond is uploaded into VRAM as without
//! reads in place, through the slot left free. Other withdrawals wait for the step's end: a
//! kernel may be reading what a record names.
//!
//! **Complete layers.** A layer of which every expert is in a VRAM slot or published when a step
//! begins needs nothing of the host in that step, whatever its router picks: no expert it holds
//! so leaves in the step (a layer's experts move only for its own misses, and it has none), and
//! the entry of one that a promotion has brought into a slot is written once the layer has passed.
//! On a device whose steps are split at the experts such a layer can be enqueued whole, once the
//! step's stream waits for what the store has enqueued so far. The store looks for them where it
//! was asked to ([`ExpertStore::watch_complete_layers`]), and reads the experts that neither tier
//! holds into a layer whose tiers have the room for all of its experts; the balance between the
//! layers (`balance.rs`) then leaves a layer the slots that room needs. The owner says which
//! layers it enqueues so ([`ExpertStore::run_ahead`]): their tables stand still until the step
//! has passed them, and those of the others, a wide step's among them, take entries as ever.
//!
//! **Giving memory back.** The RAM tier moves experts between its slots when it gives pieces
//! back ([`ExpertStore::shrink_ram`]), so every record is withdrawn first; the next step
//! publishes again.

use ares_cuda::FarExpert;

use super::{ExpertStore, SlotDevice, Source, StoreError, WAITED_ON_ITS_WAY, Wanted, ram_source};

/// What the store keeps of the experts the devices read where they lie in RAM.
#[derive(Debug)]
pub(super) struct Far {
    /// Per device: whether its decode kernels read the RAM tier in place.
    on: Vec<bool>,
    /// Per layer of the store and expert: whether its record is published (and the expert
    /// held in its RAM slot).
    published: Vec<Vec<bool>>,
    /// Slots of a layer's RAM tier that no hold keeps, at the start of a step: room for the
    /// reads from the file the step may wait for, without withdrawing a record in the step
    /// (`ExpertStore::far_make_room`).
    reserve: usize,
    /// Whether every step looks for the complete layers, and which they are in the running step.
    watch: bool,
    complete: Vec<bool>,
    /// The complete layers the running step was enqueued ahead at ([`ExpertStore::run_ahead`]).
    ahead: Vec<bool>,
}

impl Far {
    pub(super) fn new(devices: usize, layers: usize, experts: usize, reserve: usize) -> Self {
        Self {
            on: vec![false; devices],
            published: vec![vec![false; experts]; layers],
            reserve: reserve.max(1),
            watch: false,
            complete: vec![false; layers],
            ahead: vec![false; layers],
        }
    }

    /// Whether the kernels of `layer` may run in the step ahead of the host
    /// ([`ExpertStore::run_ahead`]).
    pub(super) fn is_ahead(&self, layer: usize) -> bool {
        self.ahead[layer]
    }
}

impl<D: SlotDevice> ExpertStore<D> {
    /// Makes the decode kernels of `device` read the experts of the RAM tier where they lie
    /// (`on`), or stop (every record is withdrawn). The device's tables of experts in RAM must
    /// exist (`CudaSlots::read_in_ram`) and the tier's memory must be mapped for it. Between
    /// steps only.
    pub fn read_in_ram(&mut self, device: usize, on: bool) -> Result<(), StoreError> {
        if self.in_step {
            return Err(StoreError::Plan("reads in RAM change in a step".into()));
        }
        self.far.on[device] = on;
        if !on {
            let layers: Vec<usize> =
                (0..self.layers.len()).filter(|l| self.layers[*l].device == device).collect();
            for layer in layers {
                for expert in 0..self.far.published[layer].len() as u32 {
                    self.far_withdraw(layer, expert)?;
                }
            }
            self.devices[device].flush_far()?;
            return Ok(());
        }
        self.far_settle()
    }

    /// Whether the decode kernels of `device` read the experts of the RAM tier where they lie.
    pub fn reads_in_ram(&self, device: usize) -> bool {
        self.far.on.get(device).copied().unwrap_or(false)
    }

    /// Whether `layer`'s misses are read in RAM: its device does, and it is no drafter's layer,
    /// whose links leave out what VRAM does not hold.
    pub(super) fn far_layer(&self, layer: usize) -> bool {
        let g = &self.layers[layer];
        !g.drafter && self.reads_in_ram(g.device)
    }

    /// Whether `expert` of `layer` is read where it lies in RAM now.
    pub fn is_published(&self, layer: usize, expert: u32) -> bool {
        self.far.published.get(layer).and_then(|p| p.get(expert as usize)).copied().unwrap_or(false)
    }

    /// Has every step from the next on look for the layers whose kernels need nothing of the host
    /// in it ([`ExpertStore::is_complete`]).
    pub fn watch_complete_layers(&mut self, on: bool) {
        self.far.watch = on;
        self.far.complete.fill(false);
        self.far.ahead.fill(false);
    }

    /// Whether every expert of `layer` was in a VRAM slot or published in RAM when the running
    /// step began. Its kernels find every pick without the host once they wait for what the
    /// store had enqueued by then ([`Slots::hand_over`](super::device::Slots::hand_over)).
    pub fn is_complete(&self, layer: usize) -> bool {
        self.in_step && self.far.complete.get(layer).copied().unwrap_or(false)
    }

    /// The owner is about to enqueue `layer` in the running step without waiting for its route
    /// record. False where the layer is not complete: then it must wait. Otherwise the layer's
    /// tables stand still until the step has passed it.
    pub fn run_ahead(&mut self, layer: usize) -> bool {
        let complete = self.is_complete(layer);
        if complete {
            self.far.ahead[layer] = true;
        }
        complete
    }

    /// The VRAM slots `layer` needs for the tiers to hold all of its experts beside the RAM slots
    /// that no record keeps: with fewer it is never complete. `None` where nobody looks for
    /// complete layers, or the layer is not read in RAM.
    pub(super) fn far_room(&self, layer: usize) -> Option<usize> {
        if !self.far.watch || !self.far_layer(layer) {
            return None;
        }
        let ram = self.ram.sets[layer].n_slots();
        let reserve = self.far.reserve.min(ram / 4).max(1);
        Some((self.far.published[layer].len() + reserve).saturating_sub(ram))
    }

    /// At the start of a step, once [`ExpertStore::far_settle`] has published: finds the
    /// complete layers. What no tier holds of a layer that has room for all of its experts is
    /// read into RAM, as a guess behind everything a step waits for.
    pub(super) fn far_find_complete(&mut self) {
        if !self.far.watch {
            return;
        }
        for layer in 0..self.layers.len() {
            self.far.complete[layer] = false;
            self.far.ahead[layer] = false;
            let Some(room) = self.far_room(layer) else { continue };
            let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
            let published = &self.far.published[layer];
            let outside: Vec<u32> = (0..published.len() as u32)
                .filter(|e| !published[*e as usize] && !vram.contains(*e))
                .collect();
            // The entry of an expert that a wide step left in transit is written behind its bytes
            // on a stream that no step waits for: while one is on its way the layer is not one
            // whose tables stand still.
            self.far.complete[layer] = outside.is_empty() && !self.transit.adopts_into(layer);
            if outside.is_empty() || vram.n_slots() < room {
                continue;
            }
            let absent: Vec<u32> = outside
                .into_iter()
                .filter(|e| !ram.contains(*e) && !ram.is_loading(*e) && !vram.is_loading(*e))
                .collect();
            self.guess_experts(layer, &absent);
        }
    }

    /// A record of a layer enqueued ahead names a pick that neither tier has for the device: its
    /// kernels may have run without the expert, so the step must not end as if it had one.
    fn far_missed(&self, layer: usize, expert: u32) -> Result<(), StoreError> {
        if !self.far.is_ahead(layer) {
            return Ok(());
        }
        Err(StoreError::Plan(format!(
            "expert {expert} of layer {layer} was in no tier for a step enqueued ahead of the host"
        )))
    }

    /// Publishes `expert` of `layer` where the RAM tier holds it; in a step at once (`now`),
    /// otherwise with the next flush. False where the tier does not hold it, or where the CPU
    /// claimed it for the running step.
    pub(super) fn far_publish(
        &mut self,
        layer: usize,
        expert: u32,
        now: bool,
    ) -> Result<bool, StoreError> {
        if self.far.published[layer][expert as usize] {
            return Ok(true);
        }
        // The kernels of CUDA read the experts at their host addresses, which a piece with
        // memory of its own (the driver's, on a device that takes no host pages, #438) does
        // not have in the region.
        if !self.region.in_place() {
            return Err(StoreError::Plan(
                "experts read where they lie in RAM need the tier in place".into(),
            ));
        }
        let Some(local) = self.ram.sets[layer].slot(expert) else { return Ok(false) };
        if self.in_step && self.claimed_in_step(layer, expert) {
            return Ok(false);
        }
        let (pool, slot) = (self.ram.pool_of[layer], self.ram.slot(layer, local));
        let skips = self.ram_skip[pool][slot as usize];
        let at = |part: usize| self.ram_part(layer, local, part) as u64 + u64::from(skips[part]);
        let record = FarExpert { gate: at(0), up: at(1), down: at(2) };
        self.devices[self.layers[layer].device].publish(layer, expert, record, now)?;
        self.ram.sets[layer].hold(expert);
        self.far.published[layer][expert as usize] = true;
        self.stats.far_published += 1;
        Ok(true)
    }

    /// Withdraws the record of `expert` of `layer`, if it is published, with the next flush.
    /// Between steps, or in a step for an expert the layer's route record did not pick
    /// ([`ExpertStore::far_make_room`]): a kernel may be reading what a record names.
    pub(super) fn far_withdraw(&mut self, layer: usize, expert: u32) -> Result<(), StoreError> {
        if !self.far.published[layer][expert as usize] {
            return Ok(());
        }
        self.devices[self.layers[layer].device].withdraw(layer, expert)?;
        self.ram.sets[layer].release(expert);
        self.far.published[layer][expert as usize] = false;
        Ok(())
    }

    /// Withdraws every record: before the RAM tier moves its experts. Between steps only.
    pub(super) fn far_withdraw_all(&mut self) -> Result<(), StoreError> {
        let mut any = false;
        for layer in 0..self.layers.len() {
            for expert in 0..self.far.published[layer].len() as u32 {
                any |= self.far.published[layer][expert as usize];
                self.far_withdraw(layer, expert)?;
            }
        }
        if any {
            for device in &mut self.devices {
                device.flush_far()?;
            }
        }
        Ok(())
    }

    /// Between steps: publishes what the RAM tier holds and VRAM does not, the hottest first,
    /// as far as the reserve of each layer leaves room; withdraws what VRAM holds and, where a
    /// layer has less room than the reserve, its coldest records.
    pub(super) fn far_settle(&mut self) -> Result<(), StoreError> {
        if !self.far.on.iter().any(|on| *on) {
            return Ok(());
        }
        for layer in 0..self.layers.len() {
            if !self.far_layer(layer) {
                continue;
            }
            let n = self.far.published[layer].len() as u32;
            for expert in 0..n {
                if self.vram.sets[layer].contains(expert) {
                    self.far_withdraw(layer, expert)?;
                }
            }
            let room = self.ram.sets[layer].room(self.step);
            let reserve = self.far.reserve.min(self.ram.sets[layer].n_slots() / 4).max(1);
            let heat = self.heat.layer(layer);
            if room < reserve {
                let mut published: Vec<(f32, u32)> = (0..n)
                    .filter(|e| self.far.published[layer][*e as usize])
                    .map(|e| (heat[e as usize], e))
                    .collect();
                published.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (_, expert) in published.into_iter().take(reserve - room) {
                    self.far_withdraw(layer, expert)?;
                }
                continue;
            }
            let mut outside: Vec<(f32, u32)> = (0..n)
                .filter(|e| {
                    !self.far.published[layer][*e as usize]
                        && self.ram.sets[layer].contains(*e)
                        && !self.vram.sets[layer].contains(*e)
                })
                .map(|e| (heat[e as usize], e))
                .collect();
            outside.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, expert) in outside.into_iter().take(room - reserve) {
                self.far_publish(layer, expert, false)?;
            }
        }
        for device in 0..self.devices.len() {
            if self.far.on[device] {
                self.devices[device].flush_far()?;
            }
        }
        Ok(())
    }

    /// The route record of a layer whose misses are read in RAM: what VRAM holds is a hit,
    /// what is published is read in place, what the RAM tier holds is published at once, and
    /// the rest is read from the file and published when it arrives, while the kernels wait
    /// for it. Returns the picks that wait.
    ///
    /// Every pick read in place keeps its RAM slot until the step ends, so a step of several
    /// rows, or a layer with few RAM slots, can pick more than [`Far::reserve`] leaves room
    /// for. The records of experts the layer did not pick give way first
    /// ([`ExpertStore::far_make_room`]). Where the picks still need more records than the
    /// layer's RAM slots, it holds records and reads for them in all its slots but one, and
    /// what goes beyond is uploaded into VRAM as without reads in place, through the slot left
    /// free; the kernels read it from its VRAM slot.
    /// Without this the reads of the picks beyond found no slot that no record held, and the
    /// step waited for them until it failed (review of #219).
    pub(super) fn routed_far(&mut self, layer: usize, picks: &[u32]) -> Result<usize, StoreError> {
        self.open_layer(layer, picks);
        self.far_make_room(layer, picks)?;
        // Records the layer may still hold in the step, with the reads that become records.
        // Where its picks outside VRAM and the records need more, one slot stays free of them
        // for the uploads of the rest.
        let published = self.far.published[layer].iter().filter(|p| **p).count();
        let mut budget = self.ram.sets[layer].n_slots().saturating_sub(published);
        let wanting = picks
            .iter()
            .filter(|e| {
                !self.vram.sets[layer].contains(**e) && !self.far.published[layer][**e as usize]
            })
            .count();
        if wanting > budget {
            budget = budget.saturating_sub(1);
        }
        let now = std::time::Instant::now();
        let mut missing = 0;
        for &expert in picks {
            self.stats.picks += 1;
            if self.vram.sets[layer].contains(expert) {
                self.stats.hits += 1;
                continue;
            }
            if self.far.published[layer][expert as usize] {
                self.stats.miss_from_ram += 1;
                self.stats.far_reads += 1;
                continue;
            }
            self.far_missed(layer, expert)?;
            let source = ram_source(&self.ram.sets[layer], &mut self.stats, expert);
            if budget > 0 && source == Source::Ram && self.far_publish(layer, expert, true)? {
                budget -= 1;
                self.stats.far_reads += 1;
                continue;
            }
            // Read in place once it is in RAM where the layer has room for one more record,
            // otherwise uploaded.
            let far = budget > 0;
            budget = budget.saturating_sub(1);
            self.wants.push(Wanted {
                layer,
                expert,
                since: now,
                source,
                cpu: false,
                loan: false,
                far,
            });
            missing += 1;
        }
        if missing > 0 {
            let last = self.wants.last().map_or(WAITED_ON_ITS_WAY, |w| w.source.waited());
            self.waits.push((layer, now, last));
            self.poll()?;
        }
        Ok(missing)
    }

    /// In a step, at the route record of `layer`: where the picks that must be read from the
    /// file are more than the slots of the layer's RAM tier that a read can take, withdraws
    /// the records of experts the layer did not pick, the coldest first, as far as that makes
    /// room. No kernel of the step reads them: a layer's kernels read only its picks, and the
    /// kernels of the steps before have passed the layer (they ran before its router, on the
    /// same stream). The device's table drops them with the next flush, before the next step,
    /// whose kernels wait for it.
    fn far_make_room(&mut self, layer: usize, picks: &[u32]) -> Result<(), StoreError> {
        let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
        let reads = picks
            .iter()
            .filter(|e| {
                !vram.contains(**e)
                    && !self.far.published[layer][**e as usize]
                    && !ram.contains(**e)
                    && !ram.is_loading(**e)
            })
            .count();
        let room = ram.room(self.step);
        if reads <= room {
            return Ok(());
        }
        let heat = self.heat.layer(layer);
        let mut others: Vec<(f32, u32)> = (0..self.far.published[layer].len() as u32)
            .filter(|e| self.far.published[layer][*e as usize] && !picks.contains(e))
            .map(|e| (heat[e as usize], e))
            .collect();
        others.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, expert) in others.into_iter().take(reads - room) {
            self.far_withdraw(layer, expert)?;
            self.stats.far_withdrawn_in_step += 1;
        }
        Ok(())
    }
}
