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

use crate::ram::ExpertsWorth;

use super::{ExpertStore, Place, READ_MS_GUESS, SlotDevice, StoreError, Worth};

/// The most steps of a [`Worth`] the store tells the pool.
const WORTH_STEPS: usize = 64;

/// The steps the mean of a layer's picks a step follows ([`ExpertStore::tally_picks`]): as
/// many as between two weighings of the prompt cache (`cache/weigh.rs`).
const PICKS_SPAN: f64 = 64.0;

/// Which of a pool's layers give `need` slots by value per byte (#211): each next slot the one
/// worth least, the last slot a layer holds now; among slots worth the same, the layer with the
/// most left to give, so that equal values spread as the rule without heat does. `held[i]` is
/// what layer `i` holds,
/// `spare[i]` how many of them it may give (those above its floor), `worth[i][k]` what its
/// `k`th slot spares per byte (not growing with `k`). `None` when the layers have fewer spare
/// slots than `need`.
pub(super) fn give_by_worth(
    need: usize,
    held: &[usize],
    spare: &[usize],
    worth: &[Vec<f64>],
) -> Option<Vec<usize>> {
    let mut quota = vec![0usize; held.len()];
    for _ in 0..need {
        let last = |i: usize| {
            let k = held[i] - quota[i] - 1;
            worth[i].get(k).copied().unwrap_or(0.0)
        };
        let left = |i: usize| spare[i].min(held[i]) - quota[i];
        let i = (0..held.len()).filter(|i| left(*i) > 0).min_by(|a, b| {
            last(*a).total_cmp(&last(*b)).then(left(*b).cmp(&left(*a))).then(a.cmp(b))
        })?;
        quota[i] += 1;
    }
    Some(quota)
}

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
        let upload = self.cost_model()?.upload_time(device, self.layers[layer].expert_bytes())?;
        Some((upload, self.read_ms.or(READ_MS_GUESS) / 1e3))
    }

    /// Folds the picks of the step that ended into the mean of a layer's picks a step.
    pub(super) fn tally_picks(&mut self) {
        if self.picks_now == 0 {
            return;
        }
        let layers = self.layers.iter().filter(|g| !g.drafter).count().max(1);
        let now = self.picks_now as f64 / layers as f64;
        self.picks_per_step += (now - self.picks_per_step) / PICKS_SPAN;
        self.picks_now = 0;
    }

    /// The experts a layer picks a step, as the steps measured them (the experts a row picks
    /// before the first step): an expert's share of the heat times this is its picks a step.
    pub fn picks_per_step(&self) -> f64 {
        self.picks_per_step
    }

    /// What each RAM slot of `layer` that the plan gave it spares per byte a step, from the
    /// first (#211): the `k`th holds the `k`th hottest expert after those VRAM holds, whose
    /// picks a step it spares a read from the drive. By rank, not by what the slots hold or
    /// whether the tier gave them up: the same heat gives the same values. `None` while the
    /// layer has no heat.
    pub(super) fn ram_slot_worth(&self, layer: usize) -> Option<Vec<f64>> {
        let heat = self.heat.layer(layer);
        let total: f64 = heat.iter().map(|h| f64::from(h.max(0.0))).sum();
        if total <= 0.0 {
            return None;
        }
        let mut shares: Vec<f64> = heat.iter().map(|h| f64::from(h.max(0.0)) / total).collect();
        shares.sort_by(|a, b| b.total_cmp(a));
        let per_byte = self.picks_per_step * self.drive_seconds();
        let skip = self.vram.slots(layer);
        let planned = self.ram.locals(layer).len();
        Some(
            (0..planned).map(|k| shares.get(skip + k).copied().unwrap_or(0.0) * per_byte).collect(),
        )
    }

    /// The bytes of the region a RAM slot of `layer` takes: what the tier gives up with it,
    /// the stride and its share of the page its piece is rounded to
    /// ([`StorePlan::ram_slot_room`](super::StorePlan::ram_slot_room)).
    pub fn ram_slot_room(&self, layer: usize) -> u64 {
        self.pieces.layout.slot_room(self.ram.pool_of[layer])
    }

    /// What the slots of the tier in RAM spare a step, for the prompt cache, which weighs its
    /// conversations against them: of the slots the plan gave each layer those above its floor, by
    /// rank (`ExpertStore::ram_slot_worth`), and the time a byte takes from the drive. The answer
    /// depends on the heat and the prices, not on what the tier gave up before: held to it, the
    /// tier stays where it is. `None` while no layer has heat.
    pub fn ram_worth(&self) -> Option<ExpertsWorth> {
        let mut slots = Vec::new();
        let mut known = false;
        for layer in (0..self.layers.len()).filter(|l| !self.layers[*l].drafter) {
            let Some(worth) = self.ram_slot_worth(layer) else { continue };
            known = true;
            let room = self.ram_slot_room(layer);
            let above = worth.into_iter().skip(self.ram.floor[layer]);
            slots.extend(above.map(|per_byte| (room, per_byte)));
        }
        known.then(|| ExpertsWorth { slots: steps_of(slots), drive: self.drive_seconds() })
    }

    /// Seconds a byte of the experts takes from the drives under load, as the reader measured it
    /// lately; before that, by what a read that a step waits for takes.
    fn drive_seconds(&self) -> f64 {
        let rate: f64 = (self.reader.drive_stats().iter())
            .map(|drive| match drive.shared_ns_per_mib {
                0 => drive.alone_ns_per_mib,
                shared => shared,
            })
            .filter(|ns| *ns > 0)
            .map(|ns| f64::from(1 << 20) / (ns as f64 / 1e9))
            .sum();
        match rate > 0.0 {
            true => 1.0 / rate,
            false => self.read_ms.or(READ_MS_GUESS) / 1e3 / self.ram_slot_room(0).max(1) as f64,
        }
    }

    /// What the store's bytes in each place spare a step, for the pool's division across models
    /// (#211, [`Worth`]): in VRAM of a device the slots of its layers, each the picks of the
    /// expert it holds times an upload (once the device's uploads were timed); in RAM the slots
    /// past what VRAM holds, each its picks times a read from the drive. Hottest first, in at
    /// most [`WORTH_STEPS`] steps. Empty while the store has no heat.
    pub(super) fn worth_curves(&self, ordinals: &[u32]) -> Vec<(Place, Worth)> {
        let read = self.read_ms.or(READ_MS_GUESS) / 1e3;
        let picked = self.picks_per_step;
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
            let room = self.ram_slot_room(layer);
            let skip = self.vram.slots(layer);
            ram.extend(picks.iter().skip(skip).map(|p| (room, p * read / room as f64)));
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
                // A layer that steps run ahead at keeps what holds all of its experts (`far.rs`);
                // one that lacks that already may give more.
                let floor = match self.far_room(*layer) {
                    Some(room) if room <= current[i] => room.max(self.vram.floor[*layer]),
                    _ => self.vram.floor[*layer],
                };
                for _ in target[i]..current[i] {
                    if self.vram.slots(*layer) <= floor {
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

    /// The RAM tier gives the slots worth least, whichever layers hold them (review of #211:
    /// every layer gave in proportion to its slots above the floor, also those worth more
    /// than the prompt cache's pages), and none below a floor.
    #[test]
    fn the_slots_worth_least_go_first_and_no_layer_below_its_floor() {
        let worth =
            vec![vec![9.0, 8.0, 7.0, 6.0], vec![5.0, 4.0, 3.0, 2.0], vec![9.0, 9.0, 9.0, 1.0]];
        let (held, spare) = ([4, 4, 4], [2, 2, 2]);
        assert_eq!(give_by_worth(3, &held, &spare, &worth), Some(vec![0, 2, 1]));
        assert_eq!(give_by_worth(5, &held, &spare, &worth), Some(vec![2, 2, 1]));
        assert_eq!(give_by_worth(6, &held, &spare, &worth), Some(vec![2, 2, 2]));
        assert_eq!(give_by_worth(7, &held, &spare, &worth), None);
        // A layer that holds fewer slots than its rank list gives from the last it holds.
        assert_eq!(give_by_worth(1, &[2, 4, 4], &spare, &worth), Some(vec![0, 0, 1]));
        assert_eq!(give_by_worth(2, &[2, 4, 4], &spare, &worth), Some(vec![0, 1, 1]));
        // Slots worth the same go from the layer with the most left to give.
        let even = vec![vec![1.0, 0.0, 0.0, 0.0, 0.0]; 3];
        assert_eq!(give_by_worth(6, &[5, 5, 5], &[4, 4, 4], &even), Some(vec![2, 2, 2]));
        assert_eq!(give_by_worth(3, &[5, 5, 3], &[4, 4, 2], &even), Some(vec![2, 1, 0]));
    }
}
