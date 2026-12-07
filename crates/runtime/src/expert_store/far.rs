//! Misses read by the device where they lie in RAM (#219).
//!
//! A device whose link is fast enough reads the experts of the RAM tier in place: the tier's
//! memory is page-locked and mapped for the devices at its host addresses, and the decode
//! kernels read an expert that has no VRAM slot from there when its record is published in the
//! layer's table of experts in RAM (`ares_cuda::FarExpert`), beside the slot table. Such a miss
//! needs no host: no route record to wait for, no upload, no job of the CPU. Strata's engine
//! serves its misses so (its q4_lite tier: a pointer per expert into VRAM or into pinned host
//! memory that the kernels read over PCIe), which is the design this follows.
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
//! way or only in the file is read and published when its bytes are in RAM. The kernels wait on
//! the device for the record as for a slot, and the store keeps the rule of the host share: an
//! expert the CPU claimed for the step at a layer is not published before the step has passed
//! the layer. Withdrawals wait for the step's end: a kernel may be reading what a record names.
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
    /// reads from the file the step may wait for.
    reserve: usize,
}

impl Far {
    pub(super) fn new(devices: usize, layers: usize, experts: usize, reserve: usize) -> Self {
        Self {
            on: vec![false; devices],
            published: vec![vec![false; experts]; layers],
            reserve: reserve.max(1),
        }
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
    /// Between steps only.
    pub(super) fn far_withdraw(&mut self, layer: usize, expert: u32) -> Result<(), StoreError> {
        if !self.far.published[layer][expert as usize] {
            return Ok(());
        }
        debug_assert!(!self.in_step, "a record is withdrawn in a step");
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
    pub(super) fn routed_far(&mut self, layer: usize, picks: &[u32]) -> Result<usize, StoreError> {
        self.open_layer(layer, picks);
        let now = std::time::Instant::now();
        let mut missing = 0;
        for &expert in picks {
            self.stats.picks += 1;
            if self.vram.sets[layer].contains(expert) {
                self.stats.hits += 1;
                continue;
            }
            let source = ram_source(&self.ram.sets[layer], &mut self.stats, expert);
            if source == Source::Ram && self.far_publish(layer, expert, true)? {
                self.stats.far_reads += 1;
                continue;
            }
            self.wants.push(Wanted {
                layer,
                expert,
                since: now,
                source,
                cpu: false,
                loan: false,
                far: true,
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
}
