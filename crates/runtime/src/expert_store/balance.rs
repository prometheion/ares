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

use super::{ExpertStore, READ_MS_GUESS, SlotDevice, StoreError};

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
