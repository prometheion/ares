//! The slots of VRAM between the layers by value per byte (#211): a slot of a layer gains the
//! picks of the expert it holds times what a pick costs from the tier below, and where the tier
//! in RAM holds fewer than all of the layer's other experts, the pick of the one it would push
//! out to the drive besides (`ares_weights::LayerNeed`). The layers of a pool share a device
//! and a slot size, so an upload costs them alike; what differs is whether the RAM holds what a
//! slot gives back. Until the link was timed the heat alone divides, as before #211.
//!
//! The balance moves at most a few slots a call (`SplitRule`), every
//! [`StoreConfig::rebalance_every`](super::StoreConfig) steps, and what moved is told at most
//! every [`LOG_EVERY`] ([`ExpertStore::on_balance`]).

use std::time::{Duration, Instant};

use ares_weights::{LayerNeed, SplitRule, split_slots};

use super::{ExpertStore, Place, READ_MS_GUESS, SlotDevice, StoreError, Worth};

/// The most steps of a [`Worth`] the store tells the pool.
const WORTH_STEPS: usize = 64;

/// `units` of `(bytes, per byte)` as a [`Worth`]: the most worth first, in at most
/// [`WORTH_STEPS`] steps of about equal bytes, each worth what its units spare together.
fn steps_of(mut units: Vec<(u64, f64)>) -> Worth {
    units.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: u64 = units.iter().map(|u| u.0).sum();
    let size = total.div_ceil(WORTH_STEPS as u64).max(1);
    let mut steps: Vec<(u64, f64)> = Vec::new();
    let (mut bytes, mut gain) = (0u64, 0.0f64);
    for (b, per_byte) in units {
        bytes += b;
        gain += per_byte * b as f64;
        if bytes >= size {
            steps.push((bytes, gain / bytes as f64));
            (bytes, gain) = (0, 0.0);
        }
    }
    if bytes > 0 {
        steps.push((bytes, gain / bytes as f64));
    }
    steps.into()
}

/// The least time between two reports of slots moved between layers.
const LOG_EVERY: Duration = Duration::from_secs(10);

/// Slots that moved between the layers of a device's VRAM by value per byte since the last
/// report ([`ExpertStore::on_balance`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Balanced {
    /// The store's device.
    pub device: usize,
    /// Slots moved.
    pub moved: u64,
    /// The layers that gave most and took most, with their slots, most first (at most three).
    pub gave: Vec<(usize, u64)>,
    pub took: Vec<(usize, u64)>,
    /// What the moves were priced by: an upload and a read from the drive in seconds, measured;
    /// `None` while the link was not timed (the heat alone).
    pub prices: Option<(f64, f64)>,
}

/// What moved since the last report, per store layer, and where the report goes.
#[derive(Default)]
pub(super) struct BalanceLog {
    hook: Option<Box<dyn FnMut(Balanced) + Send>>,
    /// Slots each layer gained (above 0) or gave (below) since the last report.
    moved: Vec<i64>,
    last: Option<Instant>,
}

impl<D: SlotDevice> ExpertStore<D> {
    /// `f` is told the slots moved between the layers of each device's VRAM by value per byte,
    /// at most every ten seconds.
    pub fn on_balance(&mut self, f: Box<dyn FnMut(Balanced) + Send>) {
        self.balance.hook = Some(f);
    }

    /// What a pick costs layer `layer` from the tier in RAM and what a read from the drive
    /// costs more, in seconds, once the device's uploads were timed.
    fn pick_prices(&self, layer: usize) -> Option<(f64, f64)> {
        let device = self.layers[layer].device;
        let upload = self.cost_model()?.upload_time(device)?;
        Some((upload, self.read_ms.or(READ_MS_GUESS) / 1e3))
    }

    /// The bytes of the tier in RAM worth more per byte than `per_byte`, what a byte of the
    /// prompt cache in RAM spares a step (#211): a RAM slot of a layer holds the expert after
    /// those VRAM holds, whose pick it spares a read from the drive (the layer's share of the
    /// heat times the experts a row picks), and the slots worth less give their bytes to the
    /// cache, the layers' fewest slots excepted. `None` where that says nothing: no worth of
    /// the cache measured, or no heat yet.
    pub fn ram_reach(&self, per_byte: f64) -> Option<u64> {
        if per_byte <= 0.0 {
            return None;
        }
        let read = self.read_ms.or(READ_MS_GUESS) / 1e3;
        let picked = f64::from(self.config.top_k);
        let mut cut = 0u64;
        let mut known = false;
        for layer in (0..self.layers.len()).filter(|l| !self.layers[*l].drafter) {
            let heat = self.heat.layer(layer);
            let total: f64 = heat.iter().map(|h| f64::from(h.max(0.0))).sum();
            if total <= 0.0 {
                continue;
            }
            known = true;
            let mut shares: Vec<f64> = heat.iter().map(|h| f64::from(h.max(0.0)) / total).collect();
            shares.sort_by(|a, b| b.total_cmp(a));
            let skip = self.vram.slots(layer);
            let stride = self.ram.pools[self.ram.pool_of[layer]].stride;
            let worth = |slot: usize| {
                shares.get(skip + slot).copied().unwrap_or(0.0) * picked * read / stride as f64
            };
            let mut slots = self.ram.slots(layer);
            while slots > self.ram.floor[layer] && worth(slots - 1) <= per_byte {
                slots -= 1;
                cut += stride;
            }
        }
        known.then(|| (self.region.len() as u64).saturating_sub(cut))
    }

    /// What the store's bytes in each place spare a step, for the pool's division across models
    /// (#211, [`Worth`]): in VRAM of a device the slots of its layers, each the picks of the
    /// expert it holds times an upload (once the device's uploads were timed); in RAM the slots
    /// past what VRAM holds, each its picks times a read from the drive. Hottest first, in at
    /// most [`WORTH_STEPS`] steps. Empty while the store has no heat.
    pub(super) fn worth_curves(&self, ordinals: &[u32]) -> Vec<(Place, Worth)> {
        let read = self.read_ms.or(READ_MS_GUESS) / 1e3;
        let picked = f64::from(self.config.top_k);
        let mut ram = Vec::new();
        let mut vram: Vec<Vec<(u64, f64)>> = vec![Vec::new(); ordinals.len()];
        for layer in (0..self.layers.len()).filter(|l| !self.layers[*l].drafter) {
            let heat = self.heat.layer(layer);
            let total: f64 = heat.iter().map(|h| f64::from(h.max(0.0))).sum();
            if total <= 0.0 {
                return Vec::new();
            }
            let mut picks: Vec<f64> =
                heat.iter().map(|h| f64::from(h.max(0.0)) / total * picked).collect();
            picks.sort_by(|a, b| b.total_cmp(a));
            let device = self.layers[layer].device;
            if let (Some((upload, _)), Some(curve)) =
                (self.pick_prices(layer), vram.get_mut(device))
            {
                let stride = self.vram.pools[self.vram.pool_of[layer]].stride;
                curve.extend(picks.iter().map(|p| (stride, p * upload / stride as f64)));
            }
            let stride = self.ram.pools[self.ram.pool_of[layer]].stride;
            let skip = self.vram.slots(layer);
            ram.extend(picks.iter().skip(skip).map(|p| (stride, p * read / stride as f64)));
        }
        let mut curves: Vec<(Place, Worth)> = ordinals
            .iter()
            .zip(vram)
            .filter(|(_, curve)| !curve.is_empty())
            .map(|(ordinal, curve)| (Place::Device(*ordinal), steps_of(curve)))
            .collect();
        curves.push((Place::Ram, steps_of(ram)));
        curves
    }

    /// Lets slots pass between the layers of each VRAM pool by what the next slot of a layer
    /// spares per byte against what the last of another does. Between steps only.
    pub(super) fn rebalance(&mut self) -> Result<(), StoreError> {
        if self.balance.moved.len() != self.layers.len() {
            self.balance.moved = vec![0; self.layers.len()];
        }
        for pool in 0..self.vram.pools.len() {
            let members: Vec<usize> =
                (0..self.layers.len()).filter(|l| self.vram.pool_of[*l] == pool).collect();
            let current: Vec<usize> = members.iter().map(|l| self.vram.slots(*l)).collect();
            let needs: Vec<LayerNeed<'_>> = members
                .iter()
                .map(|l| {
                    let need = LayerNeed::new(self.heat.layer(*l), 1);
                    match self.pick_prices(*l) {
                        Some((upload, read)) => LayerNeed {
                            price: upload,
                            beyond: self.ram.slots(*l),
                            pushed: read,
                            ..need
                        },
                        None => need,
                    }
                })
                .collect();
            let total: usize = current.iter().sum();
            let target = split_slots(&needs, total as u64, Some(&current), &SplitRule::default());
            let mut takers: Vec<usize> = (0..members.len())
                .flat_map(|i| std::iter::repeat_n(i, target[i].saturating_sub(current[i])))
                .collect();
            for (i, layer) in members.iter().enumerate() {
                for _ in target[i]..current[i] {
                    if self.vram.slots(*layer) <= self.vram.floor[*layer] {
                        break;
                    }
                    let Some(to) = takers.pop() else { break };
                    let given =
                        self.vram.sets[*layer].give_back(1, self.step, self.heat.layer(*layer));
                    let Some(slot) = given.first() else { break };
                    if let Some(evicted) = slot.evicted {
                        self.evict_vram(*layer, evicted, self.vram.slot(*layer, slot.slot))?;
                    }
                    self.vram.move_slot(*layer, slot.slot, members[to]);
                    self.worth_stale[*layer] = true;
                    self.stats.moved_slots += 1;
                    self.balance.moved[*layer] -= 1;
                    self.balance.moved[members[to]] += 1;
                }
            }
        }
        self.tell_balance();
        Ok(())
    }

    /// Tells what moved since the last report, at most every [`LOG_EVERY`].
    fn tell_balance(&mut self) {
        let due = self.balance.last.is_none_or(|last| last.elapsed() >= LOG_EVERY);
        if !due || self.balance.hook.is_none() || self.balance.moved.iter().all(|m| *m == 0) {
            return;
        }
        let devices = self.layers.iter().map(|s| s.device).max().map_or(0, |d| d + 1);
        let mut reports = Vec::new();
        for device in 0..devices {
            let of = |sign: i64| {
                let mut layers: Vec<(usize, u64)> = (0..self.layers.len())
                    .filter(|l| self.layers[*l].device == device)
                    .filter(|l| self.balance.moved[*l] * sign > 0)
                    .map(|l| (l, self.balance.moved[l].unsigned_abs()))
                    .collect();
                layers.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                layers
            };
            let (gave, took) = (of(-1), of(1));
            let moved: u64 = took.iter().map(|(_, n)| n).sum();
            if moved == 0 {
                continue;
            }
            let first = (0..self.layers.len()).find(|l| self.layers[*l].device == device);
            reports.push(Balanced {
                device,
                moved,
                gave: gave.into_iter().take(3).collect(),
                took: took.into_iter().take(3).collect(),
                prices: first.and_then(|l| self.pick_prices(l)),
            });
        }
        self.balance.moved.fill(0);
        self.balance.last = Some(Instant::now());
        if let Some(hook) = &mut self.balance.hook {
            for report in reports {
                hook(report);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_worth_is_the_units_most_worth_first_in_few_steps_of_their_bytes() {
        let units: Vec<(u64, f64)> = (0..1000).map(|i| (10, f64::from(i % 7))).collect();
        let worth = steps_of(units);
        assert!(worth.len() <= WORTH_STEPS, "{}", worth.len());
        assert_eq!(worth.iter().map(|s| s.0).sum::<u64>(), 10_000);
        assert!(worth.windows(2).all(|w| w[0].1 >= w[1].1), "{worth:?}");
        let gain: f64 = worth.iter().map(|(b, v)| *b as f64 * v).sum();
        assert!((gain - 10.0 * (0..1000).map(|i| f64::from(i % 7)).sum::<f64>()).abs() < 1e-6);
        assert!(steps_of(Vec::new()).is_empty());
    }
}
