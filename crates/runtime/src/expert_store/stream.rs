//! The stream of a prompt read layer by layer (a *pass*, `mixture/runtime/pass.rs` of
//! `ares-model`): the experts of the next layer that VRAM lacks go up before its router has run
//! (#304).
//!
//! A pass of a thousand rows and more picks nearly every expert of each layer. Brought after
//! the layer's route record has reached the host, the experts VRAM lacks keep the link idle
//! while the layer's micro-batches run, and the device waits for them after. So where the link
//! brings a layer's experts in less time than a layer takes to compute, the pass streams: while
//! layer `L` computes, every expert of layer `L + 1` that VRAM lacks and RAM holds goes up into
//! one half of a double buffer in the pass's loan (the other half holds layer `L`'s), the
//! hottest first, as many as a half takes. The layer's first round reads them where they lie,
//! so its misses are only what neither VRAM nor the stream holds, and they go through transit
//! as before. Nothing waits for the router, and no tier changes: the stream takes no slot, and
//! the RAM copies stay where they are.
//!
//! The caller names the half ([`StreamHalf`]), a stretch of its loan of VRAM
//! (`ExpertStore::lend_pieces`), and orders the device's work around it: the uploads wait for
//! the last kernels that read the half, the layer's kernels for the uploads. The store holds
//! the RAM copies until the device has read them. A half takes the slots the store's plan
//! gives it ([`StoreConfig::stream_slots`](super::StoreConfig::stream_slots), sized with transit
//! by [`StoreConfig::plan_transit`](super::StoreConfig::plan_transit)).

use std::collections::VecDeque;
use std::time::Instant;

use super::{ExpertStore, SlotDevice, StoreError};

/// One half of a pass's stream on a device: in pool `pool` of the device's pools, from byte `at`
/// of the pool on, room for `slots` experts the stride of [`ExpertStore::stream_plan`] apart.
/// It lies in what the device has lent ([`ExpertStore::scratch_loans`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamHalf {
    pub pool: usize,
    pub at: u64,
    pub slots: u32,
}

/// A streamed layer whose uploads are on their way.
#[derive(Clone, Debug)]
struct OnItsWay {
    /// The mark behind its uploads.
    mark: u64,
    layer: usize,
    /// The experts whose RAM copies are held until the mark has been passed.
    held: Vec<u32>,
    since: Instant,
}

/// What a device's link was measured to take for the bytes of a stream.
#[derive(Clone, Copy, Debug, Default)]
struct Link {
    /// Seconds a byte took from page-locked RAM, measured at the load.
    load: Option<f64>,
    /// The seconds and bytes of the streams' uploads the device timed since the load.
    seconds: f64,
    bytes: u64,
}

/// The streams of the devices as the store keeps them.
#[derive(Debug, Default)]
pub(super) struct Streams {
    /// Per device: what is on its way, in the order of the device's upload stream.
    on_its_way: Vec<VecDeque<OnItsWay>>,
    /// Per device: what its link was measured to take.
    link: Vec<Link>,
}

impl Streams {
    pub(super) fn new(devices: usize) -> Self {
        Self { on_its_way: vec![VecDeque::new(); devices], link: vec![Link::default(); devices] }
    }

    /// Whether an upload of a stream is on its way.
    pub(super) fn is_busy(&self) -> bool {
        self.on_its_way.iter().any(|queue| !queue.is_empty())
    }

    /// The streamed layers on their way.
    pub(super) fn busy(&self) -> usize {
        self.on_its_way.iter().map(VecDeque::len).sum()
    }
}

impl<D: SlotDevice> ExpertStore<D> {
    /// The slots of one half of a pass's stream on `device` and the bytes from one to the next
    /// (the largest slot of the device's layers that can miss), as the store's plan has them;
    /// `None` where the device streams nothing.
    pub fn stream_plan(&self, device: usize) -> Option<(u32, u64)> {
        self.transit
            .plan
            .stream
            .get(device)
            .copied()
            .filter(|(slots, stride)| *slots > 0 && *stride > 0)
    }

    /// Seconds a byte of a stream takes over the link of `device`: what the device timed of the
    /// streams' own uploads since the load ([`ExpertStore::stream_timed`]), or before any was
    /// timed what the load measured ([`ExpertStore::set_link_price`]); `None` before either.
    /// The store's upload times of the cost model are the host's, from one poll to the next,
    /// and range from 0 to a hundred times the link's (#304's review): a stream is priced by
    /// the device's clock alone.
    pub fn link_per_byte(&self, device: usize) -> Option<f64> {
        let link = self.transit.streams.link.get(device)?;
        let timed =
            (link.bytes > 0 && link.seconds > 0.0).then(|| link.seconds / link.bytes as f64);
        timed.or(link.load).filter(|per_byte| *per_byte > 0.0)
    }

    /// The load measured that a byte takes `seconds` over the link of `device`, from
    /// page-locked RAM.
    pub fn set_link_price(&mut self, device: usize, seconds: f64) {
        if let Some(link) = self.transit.streams.link.get_mut(device) {
            link.load = Some(seconds).filter(|s| *s > 0.0);
        }
    }

    /// The device timed the uploads of `bytes` of a stream into a half: they took `seconds`.
    pub fn stream_timed(&mut self, device: usize, seconds: f64, bytes: u64) {
        if let Some(link) = self.transit.streams.link.get_mut(device)
            && seconds > 0.0
            && bytes > 0
        {
            link.seconds += seconds;
            link.bytes += bytes;
        }
    }

    /// The bytes a stream uploads for an expert of `layer`.
    pub fn stream_expert_bytes(&self, layer: usize) -> u64 {
        self.layers[layer].lens.iter().map(|len| *len as u64).sum()
    }

    /// Whether uploads of a pass's stream into the loan of `device` are on their way, as far as
    /// the store has polled the device ([`ExpertStore::poll`]). A pass given up between the
    /// micro-batches of a layer leaves the uploads of its next layers on their way: its step
    /// ended behind its kernels, not behind the uploads. A pass that takes its loan over lays
    /// its rows out where the halves lay, so it waits until this is `false` (a new loan waits so
    /// in [`ExpertStore::lend_pieces`]).
    pub fn streaming(&self, device: usize) -> bool {
        self.transit.streams.on_its_way.get(device).is_some_and(|queue| !queue.is_empty())
    }

    /// Uploads into `half` the experts of `layer` that `owned` names, VRAM neither holds nor has
    /// on its way, and the RAM tier holds, the hottest first, as many as the half has slots:
    /// returns each with the byte of its pool where it starts (the half's `at` and a stride
    /// each after the one before). Their RAM copies stay held until the device has run the
    /// uploads. The caller has the uploads wait for the last kernels that read the half, and
    /// the kernels that read them for the uploads (`Slots::record_uploads`).
    pub fn stream_layer(
        &mut self,
        layer: usize,
        half: &StreamHalf,
        owned: &dyn Fn(u32) -> bool,
    ) -> Result<Vec<(u32, u64)>, StoreError> {
        let g = self.layers[layer];
        let Some((_, stride)) = self.stream_plan(g.device) else { return Ok(Vec::new()) };
        if half.slots == 0 || g.drafter {
            return Ok(Vec::new());
        }
        // The half lies in a piece the device has lent: the slots of that piece are no
        // layer's, and the pass that holds the loan alone writes them.
        let end = half.at + u64::from(half.slots) * stride;
        let loan = self
            .scratch_loans(g.device)
            .unwrap_or_default()
            .into_iter()
            .find(|loan| {
                let first = u64::from(loan.first) * loan.stride;
                loan.pool == half.pool && first <= half.at && end <= first + loan.bytes()
            })
            .ok_or_else(|| {
                StoreError::Plan(format!(
                    "a stream of {} slots at byte {} of pool {} of device {} lies in no loan",
                    half.slots, half.at, half.pool, g.device
                ))
            })?;
        let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
        let heat = self.heat.layer(layer);
        let lacking = (0..heat.len() as u32).filter(|e| {
            owned(*e) && !vram.contains(*e) && !vram.is_loading(*e) && ram.contains(*e)
        });
        // An expert beyond the range of f16 is in no round (`beyond_range`).
        let mut experts: Vec<u32> =
            lacking.filter(|e| !self.beyond.contains_key(&(layer, *e))).collect();
        experts.sort_by(|a, b| heat[*b as usize].total_cmp(&heat[*a as usize]).then(a.cmp(b)));
        self.stats.stream_left += experts.len().saturating_sub(half.slots as usize) as u64;
        experts.truncate(half.slots as usize);
        if experts.is_empty() {
            return Ok(Vec::new());
        }
        let pool = self.ram.pool_of[layer];
        let mut placed = Vec::with_capacity(experts.len());
        for (k, expert) in experts.iter().enumerate() {
            let ram_slot = self.ram.sets[layer].slot(*expert).expect("a member of the RAM tier");
            // The RAM copy stays where it is until the device has read it.
            self.ram.sets[layer].hold(*expert);
            let at = half.at + k as u64 * stride;
            let skips = self.ram_skip[pool][self.ram.slot(layer, ram_slot) as usize];
            for part in 0..3 {
                // SAFETY: inside the RAM slot's read buffer of the part.
                let src = unsafe { self.ram_part(layer, ram_slot, part).add(skips[part] as usize) };
                let to = at + g.offsets[part];
                // SAFETY: the source is the expert's bytes in its RAM slot, held until the mark
                // below has been passed; the half lies in the device's loan (checked above),
                // which the caller keeps until the kernels that read it have ended.
                unsafe {
                    self.devices[g.device].upload(
                        half.pool,
                        (to / loan.stride) as u32,
                        to % loan.stride,
                        src.cast_const(),
                        g.lens[part],
                    )?;
                }
                self.stats.stream_bytes += g.lens[part] as u64;
            }
            placed.push((*expert, at));
        }
        let mark = self.devices[g.device].mark(false)?;
        self.stats.stream_layers += 1;
        self.stats.stream_uploads += experts.len() as u64;
        self.transit.streams.on_its_way[g.device].push_back(OnItsWay {
            mark,
            layer,
            held: experts,
            since: Instant::now(),
        });
        Ok(placed)
    }

    /// Takes the streamed layers whose uploads the devices have run: their RAM copies may give
    /// way again. Never waits.
    pub(super) fn poll_stream(&mut self) -> Result<(), StoreError> {
        for device in 0..self.devices.len() {
            while let Some(front) = self.transit.streams.on_its_way[device].front() {
                if !self.devices[device].passed(front.mark)? {
                    break;
                }
                let done = self.transit.streams.on_its_way[device].pop_front().expect("a front");
                for expert in &done.held {
                    self.ram.sets[done.layer].release(*expert);
                }
                self.stats.stream_ms += done.since.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(())
    }
}
