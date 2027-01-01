//! The expert store: the way of an expert of a mixture-of-experts model from
//! the file over RAM into a VRAM slot, and what happens when a step needs an
//! expert that is not in one: it is streamed to the device or computed on
//! the CPU, whichever is sooner.
//!
//! # Tiers
//!
//! - **VRAM.** Each device has pools of slots, one pool per slot size, and
//!   each layer on the device has a number of them ([`ares_weights::SlotSet`],
//!   divided by [`ares_weights::split_slots`]). The device computes an
//!   expert from its slot, which the kernels find through the layer's slot
//!   table on the device (`ares_cuda::ExpertKernels`).
//! - **RAM.** One region of addresses, cut into slots the same way and
//!   page-locked in pieces. Reads from the file land here, in place and in
//!   the file's bytes (a read covers whole blocks, so a slot is the expert
//!   plus at most two blocks per matrix), uploads go from here, and the CPU
//!   computes from here ([`cpu`]). The tier holds what VRAM does not: an
//!   expert that VRAM holds is worth nothing here and gives way first, and an
//!   expert that VRAM evicts comes down into it. The tier follows the memory
//!   the machine has: it gives pieces back to the system, the coldest experts
//!   of every layer with them, and takes them again (`elastic.rs`).
//! - **SSD.** The file itself, read through `ares-io`: demand reads for
//!   experts a running step waits for, prefetches for guesses.
//! - **Transit and staging** (`transit.rs`). A step of many rows uses far
//!   more experts of a layer than the layer has slots, each for all its rows
//!   at once. What such a step misses is uploaded into a small pool of
//!   transit slots per device, from its RAM slot or from the file through
//!   staging slots in host memory, computed from there and released; it takes
//!   a slot of the tiers afterwards only if its heat says so.
//!
//! # A step
//!
//! The step is enqueued whole and never waits for the host. The router of a
//! layer writes a route record that reaches the host on a side stream, with
//! the layer's input rows ([`ExpertStore::routed_rows`]). For every pick
//! that has no slot, the kernels of that expert wait on the device, and the
//! store serves it one of two ways, by what its measured costs say
//! (`hybrid.rs`): it uploads the expert (from RAM, or from the file into RAM
//! first) and writes its table entry, or it claims the expert for the CPU,
//! whose workers compute it from the bytes in RAM, and delivers the sum of
//! the claimed experts' outputs for each row, which the device adds where
//! it would have added theirs. An upload becomes a member of the VRAM tier
//! only when it takes a free slot or beats the coldest member by the rule of
//! a promotion; otherwise it goes up on loan, into a slot that the next such
//! upload takes again ([`ares_weights::SlotSet::lend`]). What VRAM holds is
//! decided apart from that, between steps, from the heat, and never makes a
//! step wait. The routers of later layers applied on the device name the
//! experts of a layer before it runs ([`ExpertStore::ahead`]): only what no
//! tier holds is read, within bounds that keep the drive for the reads a step
//! waits for (`ahead.rs`). The tiers are filled between steps by a
//! [`TierFill`], from the heat ([`ExpertStore::plan_fill`]) or from a list
//! ([`ExpertStore::plan_listed_fill`]: a recorded routing, every expert, the
//! MTP block's).
//!
//! What keeps this safe without a lock or a host wait is the order of the
//! table: an entry appears on the device after the expert's bytes, and an
//! entry is removed, and its slot reused, only when no kernel can be reading
//! it. That is the case between steps, for the layers the running step has
//! passed, and, once a layer's record has arrived, for the experts of that
//! layer the router did not pick. For a layer the step has not reached, the
//! store only fills slots that are free; it keeps a few free per layer
//! ([`StoreConfig::vram_reserve`]) and frees them again between steps.
//!
//! One thread owns the store and calls it; the store never blocks. Reads run
//! on the I/O thread of `ares-io`, copies on the device.
//!
//! # Between steps
//!
//! The heat can outlive the store: [`ExpertProfile`] is a small file of it,
//! made for one model file (`profile.rs`). From the heat, a seeded one or the
//! store's own, [`ExpertStore::plan_fill`] and [`ExpertStore::advance_fill`]
//! fill what is empty in the tiers while no step runs (`fill.rs`): at the
//! start in one sweep through the file, when idle the hottest first and a few
//! at a time, stopped by the next step.

mod ahead;
mod balance;
pub mod cpu;
mod device;
mod elastic;
mod far;
mod fill;
mod hybrid;
mod mean;
mod near;
mod pool;
mod profile;
mod region;
mod scratch;
mod staged;
mod tier;
mod transit;
mod vram;
mod windows;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use ares_core::LedgerError;
use ares_io::{Buffer, Class, Completion, ExpertMap, Read, Reader};
use ares_weights::{ExpertHeat, GuessQueue, SlotSet, Start, Swap, Verdict, Want};

pub use balance::Balanced;
pub use device::{CudaSlots, SlotDevice, SlotMemory, Slots, VRAM_PIECE};
pub use elastic::RamShrink;
use elastic::{Layout, Pieces};
pub use fill::{FillOrder, FillPace, FillStats, FillTier, TierFill};
pub use hybrid::{CostModel, ExpertTypes, Miss, Serve, WideCpu, WidePick, WideSums};
pub use near::{ExpertNeighbours, NEAR_FORMAT, Near};
pub(crate) use pool::worth_past;
pub use pool::{Claim, ExpertPool, Held, Place, PoolSeat, SlotClass, Worth, divide};
pub use profile::{ExpertProfile, Ignored, PROFILE_FORMAT, ProfileKey};
pub use region::{HostRegion, Locked, Locker, PIECE, Released};
pub use scratch::ScratchLoan;
use tier::Tier;
pub use tier::{Cut, Pool, cut_pools};
pub use transit::{Named, TransitSizing};
use transit::{Transit, TransitPlan};
pub use vram::VramShrink;

impl From<ares_gpu::Error> for StoreError {
    fn from(error: ares_gpu::Error) -> Self {
        match error {
            ares_gpu::Error::Cuda(e) => Self::Cuda(e),
            ares_gpu::Error::Vulkan(e) => Self::Vulkan(e),
        }
    }
}

/// Why the store could not be built or could not go on.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error(transparent)]
    Io(#[from] ares_io::Error),
    #[error(transparent)]
    Cuda(#[from] ares_cuda::Error),
    #[error(transparent)]
    Vulkan(#[from] ares_vulkan::Error),
    #[error(transparent)]
    Ledger(#[from] LedgerError),
    #[error("expert store: {0}")]
    Plan(String),
    /// The RAM limit has no room for a piece of the tier now: the tier holds
    /// what it has and tries again later.
    #[error("expert store: {0}")]
    NoRoom(String),
}

/// The key at the reader of part `part` (a matrix) of read `read`: an expert
/// is read in three parts.
fn part_key(read: u64, part: usize) -> u64 {
    read * 4 + part as u64
}

/// What a demand read from the file is taken to cost, in milliseconds, before the store has
/// timed one.
const READ_MS_GUESS: f64 = 3.0;

/// The read that the reader's key `key` is a part of ([`part_key`]).
fn read_of(key: u64) -> u64 {
    key / 4
}

/// Where a layer's experts are computed and how an expert lies in a slot
/// there (`ares_cuda::ExpertShape` gives the numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSpec {
    /// The device that runs the layer.
    pub device: usize,
    /// Where each of the expert's matrices starts in a slot, in the order of
    /// the tensors of the [`ExpertMap`].
    pub offsets: [u64; 3],
    /// Bytes from one slot to the next.
    pub slot_bytes: u64,
    /// The layer of a drafter (a model's MTP block): its experts are in the tiers by their
    /// heat like any layer's, but its steps run on the device alone, a chain of links that
    /// the host neither waits for nor reads before the step ends. So a link leaves out a pick
    /// that has no slot in VRAM instead of waiting for it (`kernels/expert_drafter.cuh`), and
    /// the store hears of its picks as counts after the step ([`ExpertStore::record_counts`]),
    /// never as a route record: the layer never misses, takes no transit and reads nothing
    /// ahead, and while a step that only drafts runs nothing of it is evicted
    /// ([`ExpertStore::drafting`]). A loan of VRAM takes its slots first, where the CPU half's
    /// promotions bring them back ([`ExpertStore::drafter_on_loan`]).
    pub drafter: bool,
}

/// What looks at the bytes of an expert read from the file ([`ExpertStore::check_values`]):
/// given its layer and its three matrices, the largest magnitude of a weight when the expert
/// is beyond the range it checks.
pub type ValueCheck = Box<dyn Fn(usize, [&[u8]; 3]) -> Option<f32> + Send + Sync>;

/// The budgets and rules of a store.
#[derive(Clone, Debug)]
pub struct StoreConfig {
    /// The most rows a decode step has, and the experts a row picks: a layer
    /// gets at least the slots one step can need.
    pub max_rows: u32,
    pub top_k: u32,
    /// Bytes of VRAM for expert slots, per device.
    pub vram_bytes: Vec<u64>,
    /// Bytes of RAM for the tier in host memory, and the most of them that are memory the devices
    /// reach, which staging takes its slots from.
    pub ram_bytes: u64,
    pub ram_visible: u64,
    /// Free slots kept per layer in VRAM for experts that arrive before
    /// their layer runs.
    pub vram_reserve: usize,
    /// The most expert reads in flight for guesses; demand reads always start.
    pub read_lanes: usize,
    /// Heat is multiplied by `heat_decay` every `decay_every` steps.
    pub heat_decay: f32,
    pub decay_every: u64,
    /// Every this many steps, slots pass between the layers of a pool by
    /// need; 0 never moves any.
    pub rebalance_every: u64,
    /// Transit slots per device (`transit.rs`), taken from the device's bytes
    /// for slots; a device that is not named has none.
    pub transit_slots: Vec<u32>,
    /// Staging slots in host memory for experts on their way from the file
    /// into transit, taken from the bytes of the RAM tier.
    pub staging_slots: u32,
    /// The bytes of a piece of the RAM tier, about: what the tier locks or
    /// gives back to the system at a time. A piece is whole slots of one
    /// pool.
    pub ram_piece: u64,
    /// An expert that rows verifying drafts left without a read
    /// ([`ExpertStore::set_windows`]) is read into RAM as a guess, for the
    /// steps after: the token of a left row is most often the next step's,
    /// whose first row needs the same experts. Without the read that row
    /// waits for them in the next step, alone in its layer.
    pub read_left: bool,
    /// Whether the CPU computes the experts a step needs that VRAM cannot take (any
    /// [`Serve`] but [`Serve::Stream`]). Then a layer may have fewer slots in VRAM than a
    /// decode step can pick there, when the device's bytes do not hold that many: the slots
    /// of RAM hold the rest for the CPU, and the store never uploads into a slot whose
    /// expert the running step picked. Without it every layer has a step's picks in VRAM.
    pub cpu_serves: bool,
    /// The slots a drafter's layer ([`LayerSpec::drafter`]) takes in each round of a slot per
    /// layer: 1, or where two devices share each layer of the model (each holds slots for half
    /// of its experts) as many as share them, since the drafter's layer holds all of its experts
    /// on one device. So the drafter keeps the share of its experts in VRAM that the model's
    /// layers have.
    pub drafter_rounds: usize,
    /// The most bytes of one buffer each device makes (`ares_gpu::Device::max_buffer_bytes`:
    /// Vulkan's `maxBufferSize`, 4 GiB on AMD's RADV and Intel's ANV); a device that is not
    /// named has no limit. A pool of slots is one buffer, so the tier cuts the layers of one
    /// slot size into several pools under it, and the transit pool stays under it (#322).
    pub largest_buffer: Vec<u64>,
}

impl StoreConfig {
    /// The free slots kept per layer in VRAM unless a store is told otherwise
    /// ([`StoreConfig::vram_reserve`]).
    pub const VRAM_RESERVE: usize = 8;

    /// How heat ages unless a store is told otherwise ([`StoreConfig::heat_decay`],
    /// [`StoreConfig::decay_every`]): times 0.9 every 32 steps, so half of it is from the last
    /// 210 steps or so. The pool of the process's tiers ages the heat of its models the same
    /// way (`pool.rs`).
    pub const HEAT_DECAY: f32 = 0.9;
    pub const DECAY_EVERY: u64 = 32;

    /// The rules the engine uses, for steps of up to `max_rows` rows of
    /// `top_k` experts and the given budgets.
    pub fn new(max_rows: u32, top_k: u32, vram_bytes: Vec<u64>, ram_bytes: u64) -> Self {
        Self {
            max_rows,
            top_k,
            vram_bytes,
            ram_bytes,
            ram_visible: u64::MAX,
            vram_reserve: Self::VRAM_RESERVE,
            read_lanes: 8,
            heat_decay: Self::HEAT_DECAY,
            decay_every: Self::DECAY_EVERY,
            rebalance_every: 256,
            transit_slots: Vec::new(),
            staging_slots: 0,
            ram_piece: PIECE as u64,
            read_left: true,
            cpu_serves: false,
            drafter_rounds: 1,
            largest_buffer: Vec::new(),
        }
    }

    /// The most bytes of one buffer on `device` ([`StoreConfig::largest_buffer`]).
    pub fn largest_buffer(&self, device: usize) -> u64 {
        self.largest_buffer.get(device).copied().unwrap_or(u64::MAX)
    }

    /// The slots `layer` takes in each round of a slot per layer.
    fn weight(&self, layer: &LayerSpec) -> usize {
        if layer.drafter { self.drafter_rounds.max(1) } else { 1 }
    }

    /// The slots a layer needs in VRAM for steps of `rows` rows: what they
    /// can pick there and the free slots for experts that arrive before the
    /// layer runs.
    pub fn slots_for(&self, rows: u32) -> usize {
        (rows * self.top_k) as usize + self.vram_reserve
    }

    /// The fewest slots a layer keeps in VRAM: a decode step's and the free
    /// ones, or where the CPU computes what VRAM cannot take
    /// ([`StoreConfig::cpu_serves`]) a row's picks alone. With the CPU no miss
    /// waits for a free slot (the store keeps none free between steps), so a
    /// small card gives its slots to experts instead of to free ones.
    pub fn vram_floor(&self) -> usize {
        match self.cpu_serves {
            true => self.top_k as usize,
            false => self.slots_for(self.max_rows),
        }
    }
}

/// Where a layer's matrices are in a slot of each tier.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    device: usize,
    /// The pool of the layer among its device's pools.
    device_pool: usize,
    offsets: [u64; 3],
    lens: [usize; 3],
    /// Where each matrix's read buffer starts in a RAM slot.
    ram_bases: [usize; 3],
    /// A drafter's layer ([`LayerSpec::drafter`]).
    drafter: bool,
}

impl Geometry {
    /// The bytes of an expert of the layer: what its upload brings.
    fn expert_bytes(&self) -> u64 {
        self.lens.iter().map(|len| *len as u64).sum()
    }
}

/// The slots a store will have: what [`StorePlan::new`] works out, for
/// the caller to allocate the devices' pools and the RAM region from.
#[derive(Debug)]
pub struct StorePlan {
    config: StoreConfig,
    n_experts: usize,
    block: usize,
    layers: Vec<Geometry>,
    vram: Tier,
    ram: Tier,
    transit: TransitPlan,
    /// Where the RAM tier's slots and staging lie in the region.
    layout: Layout,
}

impl StorePlan {
    /// The pools of `device` as `(slot bytes, slots)`, in the order a
    /// [`SlotDevice`] numbers them: the pools of the tier, then the transit
    /// pool if the device has one.
    pub fn device_pools(&self, device: usize) -> Vec<(u64, u32)> {
        let tier = self.vram.pools.iter().filter(|p| p.place == device);
        let transit = self.transit.pools.get(device).copied().flatten();
        tier.map(|p| (p.stride, p.slots))
            .chain(transit.map(|(_, stride, slots)| (stride, slots)))
            .collect()
    }

    /// The configuration the plan was made with.
    pub fn config(&self) -> &StoreConfig {
        &self.config
    }

    /// The layers whose slots in VRAM alone would pass their device's largest buffer and
    /// have fewer than the others of their device: the most one buffer holds (#322).
    pub fn vram_cut(&self) -> &[Cut] {
        &self.vram.cut
    }

    /// Bytes of the expert slots of the tier on `device`.
    pub fn vram_bytes(&self, device: usize) -> u64 {
        self.vram.bytes(device)
    }

    /// Bytes of the transit slots on `device`.
    pub fn transit_bytes(&self, device: usize) -> u64 {
        self.transit.bytes(device)
    }

    /// Transit slots on `device` and staging slots in host memory.
    pub fn transit_slots(&self, device: usize) -> (u32, u32) {
        let slots = self.transit.pools.get(device).copied().flatten().map_or(0, |pool| pool.2);
        (slots, self.transit.stage_slots)
    }

    /// Bytes of the region the RAM tier and staging need, aligned to
    /// [`StorePlan::block`]: their slots, in pieces that start on pages.
    pub fn ram_bytes(&self) -> usize {
        self.layout.len
    }

    /// Bytes from one slot of `layer` to the next in the RAM tier: the expert
    /// and the blocks its reads cover.
    pub fn ram_slot_bytes(&self, layer: usize) -> u64 {
        self.ram.pools[self.ram.pool_of[layer]].stride
    }

    /// Bytes of the region a slot of `layer` takes in the RAM tier: [`StorePlan::ram_slot_bytes`]
    /// and its share of the page its piece is rounded up to. The tier gives up and takes back
    /// these, and [`ExpertStore::ram_worth`] counts in them.
    pub fn ram_slot_room(&self, layer: usize) -> u64 {
        self.layout.slot_room(self.ram.pool_of[layer])
    }

    /// The alignment reads need of the region.
    pub fn block(&self) -> usize {
        self.block
    }

    /// The slots `layer` starts with in VRAM and in RAM.
    pub fn slots(&self, layer: usize) -> (usize, usize) {
        (self.vram.slots(layer), self.ram.slots(layer))
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }
}

/// Where a missing expert was when its layer's record arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// In RAM: an upload away.
    Ram,
    /// On its way already, as a guess: a read or an upload was running.
    OnItsWay,
    /// Only in the file.
    Disk,
}

#[derive(Clone, Copy, Debug)]
struct Wanted {
    layer: usize,
    expert: u32,
    since: Instant,
    source: Source,
    /// The CPU computes it once its bytes are in RAM; otherwise it is
    /// uploaded.
    cpu: bool,
    /// Uploaded on loan ([`ares_weights::SlotSet::lend`]): for the step that
    /// missed it, into the slot of a member that is worth nothing or the
    /// coldest one, without being worth a member's place itself.
    loan: bool,
    /// Read by the device where it lies in RAM once its bytes are there (`far.rs`).
    far: bool,
}

#[derive(Debug)]
struct ReadOp {
    layer: usize,
    expert: u32,
    swap: Swap,
    parts_left: u8,
    failed: bool,
    demand: bool,
    /// Started ahead of a router for a predicted pick ([`ExpertStore::ahead`]).
    ahead: bool,
    since: Instant,
}

#[derive(Clone, Copy, Debug)]
enum DeviceOp {
    /// RAM to VRAM, the table entry behind the bytes: commit the slot,
    /// release the RAM copy.
    Upload { layer: usize, swap: Swap },
    /// RAM to VRAM, the bytes only: the entry is written when no step is at
    /// the layer (`hybrid.rs`).
    Promotion { layer: usize, swap: Swap },
    /// VRAM to RAM: commit the RAM slot.
    Demote { layer: usize, swap: Swap },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The running step has not routed the layer yet.
    Ahead,
    /// Its record has arrived; its kernels may be running.
    Open,
    /// The step is past it, or no step runs.
    Passed,
}

/// What a layer waited for last, in the order of [`StoreStats::wait_last_ms`].
pub const WAITED_FOR: [&str; 4] = ["cpu", "ram", "file", "on its way"];
const WAITED_CPU: usize = 0;
const WAITED_RAM: usize = 1;
const WAITED_FILE: usize = 2;
const WAITED_ON_ITS_WAY: usize = 3;

impl Source {
    /// Where a miss of this source is counted in [`StoreStats::wait_last_ms`].
    fn waited(self) -> usize {
        match self {
            Source::Ram => WAITED_RAM,
            Source::Disk => WAITED_FILE,
            Source::OnItsWay => WAITED_ON_ITS_WAY,
        }
    }
}

/// What the store did, since the last [`ExpertStore::take_stats`].
#[derive(Clone, Debug, Default)]
pub struct StoreStats {
    pub steps: u64,
    /// Experts the routers picked, and how many of them were in a slot when
    /// the record arrived.
    pub picks: u64,
    pub hits: u64,
    /// The misses, by where the expert was.
    pub miss_from_ram: u64,
    pub miss_from_disk: u64,
    pub miss_on_its_way: u64,
    /// Reads of experts from the file, and their bytes (whole blocks).
    pub demand_reads: u64,
    pub guess_reads: u64,
    pub demand_read_bytes: u64,
    pub guess_read_bytes: u64,
    pub failed_reads: u64,
    /// Experts copied into VRAM slots.
    pub uploads: u64,
    pub upload_bytes: u64,
    /// Uploads, into those slots or into transit, of experts in ordinary memory, which went
    /// through staging (`staged.rs`).
    pub staged_uploads: u64,
    /// Misses the devices read where they lie in RAM (`far.rs`), and records published for
    /// them.
    pub far_reads: u64,
    pub far_published: u64,
    /// Records withdrawn in a step to make room for the step's reads (`far.rs`).
    pub far_withdrawn_in_step: u64,
    /// Experts copied from a VRAM slot back to RAM when they were evicted.
    pub demotions: u64,
    pub demote_bytes: u64,
    pub evictions: u64,
    /// Slots that passed from one layer to another.
    pub moved_slots: u64,
    /// For every miss: milliseconds from the arrival of the record to the
    /// expert being usable in its slot.
    pub miss_ms: Vec<f32>,
    /// The same for the misses that had to be read from the file.
    pub disk_miss_ms: Vec<f32>,
    /// And for those that were in RAM: the time of an upload.
    pub ram_miss_ms: Vec<f32>,
    /// Experts the CPU computed, the (expert, row) pairs that was, and the
    /// jobs it was done in.
    pub cpu_experts: u64,
    pub cpu_pairs: u64,
    pub cpu_jobs: u64,
    /// Milliseconds the workers spent in those jobs, summed over the workers.
    pub cpu_busy_ms: f64,
    /// For every layer the CPU had a part in: milliseconds from the arrival
    /// of the record to the delivery of the sums.
    pub cpu_ms: Vec<f32>,
    /// For the same layers: milliseconds from the arrival of the record to
    /// the end of the last task of its jobs (the rest of `cpu_ms` is the
    /// time until the store noticed and delivered the sums).
    pub cpu_done_ms: Vec<f32>,
    /// And from the arrival of the record to the creation of its first job.
    pub cpu_start_ms: Vec<f32>,
    /// Experts that took a VRAM slot between steps, by heat.
    pub promotions: u64,
    /// Experts a step missed that were uploaded on loan.
    pub loans: u64,
    /// Milliseconds the reads of experts a step waited for took, from their
    /// start to the bytes being in RAM, summed over the experts.
    pub demand_read_ms: f64,
    /// Milliseconds layers waited for what they missed, summed over the
    /// layers: from the arrival of a record to the last of its misses being
    /// in a slot or delivered.
    pub wait_ms: f64,
    /// The same, by what a layer waited for last ([`WAITED_FOR`]): the CPU's sums of
    /// experts that were in RAM, an upload from the RAM tier, an expert read from the file
    /// (uploaded, or computed by the CPU when its bytes had landed), an expert that was on
    /// its way when the record arrived; and how many layers waited so.
    pub wait_last_ms: [f64; 4],
    pub waits_last: [u64; 4],
    /// Experts uploaded into transit slots, how many of them from the RAM
    /// tier (the others from the file through staging), and their bytes.
    pub transit_uploads: u64,
    pub transit_from_ram: u64,
    pub transit_upload_bytes: u64,
    /// Reads of experts from the file into staging that a record asked for,
    /// reads that were started ahead of a record on a guess, and the bytes of
    /// both (whole blocks).
    pub transit_reads: u64,
    pub transit_ahead_reads: u64,
    pub transit_read_bytes: u64,
    /// Of the guesses, those a record then named and those that were dropped
    /// after their read had started.
    pub transit_ahead_used: u64,
    pub transit_ahead_unused: u64,
    /// Milliseconds from asking for an expert to its being usable in
    /// transit, summed over the experts.
    pub transit_ms: f64,
    /// Guessed reads that came back before a record named them, and the
    /// milliseconds from the guess to the bytes being in staging, summed.
    pub transit_ahead_done: u64,
    pub transit_ahead_ms: f64,
    /// Guesses of wide steps that were not read: their class of guesses is named less
    /// often than not (`transit.rs`).
    pub transit_ahead_left: u64,
    /// Guesses of wide steps that the RAM tier held and that went up into transit slots
    /// before their layer's record, and of them those it named and those it did not.
    pub transit_guess_uploads: u64,
    pub transit_guess_uploads_used: u64,
    pub transit_guess_uploads_unused: u64,
    /// Experts that came from the file through staging and were kept in the
    /// RAM tier afterwards, by their heat.
    pub transit_admitted: u64,
    /// Experts that took a slot of the VRAM tier from their transit slot, by
    /// their heat.
    pub transit_adopted: u64,
    /// Pieces of the RAM tier given back to the system and taken again, and
    /// the experts that left the tier with the pieces given back.
    pub pieces_released: u64,
    pub pieces_locked: u64,
    pub piece_evictions: u64,
    /// Pieces of the VRAM tier given back to the device and taken again (`vram.rs`).
    pub vram_pieces_released: u64,
    pub vram_pieces_taken: u64,
    /// The read-ahead of predicted picks ([`ExpertStore::ahead`]): experts a prediction
    /// named for a layer before its router ran (each once per step), and of them those the
    /// router then picked.
    pub predicted: u64,
    pub predicted_picked: u64,
    /// Reads from the file started ahead of a router for predicted experts that no tier
    /// held, and their bytes (whole blocks); of those, the experts the router then picked
    /// and those it did not (their read cancelled or come back for nothing).
    pub ahead_reads: u64,
    pub ahead_read_bytes: u64,
    pub ahead_used: u64,
    pub ahead_wasted: u64,
    /// Predicted experts in no tier that were not read: their place in the predictions is
    /// picked less often than not, or the bounds of the read-ahead left no room before the
    /// layer's router ran.
    pub ahead_left: u64,
    /// Predicted experts that no tier held when they were named, read ahead or not, and of
    /// them those the router then picked: what a read ahead of every one would have got.
    pub predicted_in_file: u64,
    pub predicted_in_file_picked: u64,
    /// For every pick whose read had started ahead and was still on its way when its
    /// record arrived: milliseconds from the record to its bytes being in RAM.
    pub ahead_miss_ms: Vec<f32>,
    /// VRAM lent by the slots (`scratch.rs`): loans made, and experts moved out of
    /// the lent slots into slots the layers gave.
    pub scratch_loans: u64,
    pub scratch_moves: u64,
    /// Slots of a drafter's layer that loans took ([`ExpertStore::drafter_on_loan`]).
    pub drafter_slots_lent: u64,
    /// Steps that only draft begun while a loan held a drafter's slots: their links found
    /// none of its experts. The model pauses its drafts while a loan holds them
    /// (`Model::drafters_paused`), so this stays 0 unless that pause is broken.
    pub drafting_on_loan: u64,
}

/// The expert tiers of a model and the work that feeds them.
pub struct ExpertStore<D: SlotDevice> {
    config: StoreConfig,
    /// The block of the files' direct reads: read buffers are whole blocks.
    block: usize,
    map: ExpertMap,
    reader: Reader,
    devices: Vec<D>,
    region: HostRegion,
    layers: Vec<Geometry>,
    vram: Tier,
    ram: Tier,
    heat: ExpertHeat,
    /// The heat as the RAM tier sees it: nothing for experts VRAM holds.
    ram_worth: ExpertHeat,
    worth_stale: Vec<bool>,
    /// Whether the steps teach the heat ([`ExpertStore::learn`]).
    learning: bool,
    guesses: GuessQueue,
    /// Per RAM pool and slot: where each matrix's bytes start in its buffer.
    ram_skip: Vec<Vec<[u32; 3]>>,
    step: u64,
    in_step: bool,
    /// A step that only drafts runs: its links read the drafter layers' slots without the
    /// store's knowing which ([`ExpertStore::drafting`]).
    drafting: bool,
    /// When the running step began: the one clock of a step, which the CPU
    /// half and the read-ahead both take its time from.
    step_began: Option<Instant>,
    /// The tiers are being filled and no step has begun since.
    phase: Vec<Phase>,
    reads: HashMap<u64, ReadOp>,
    next_read: u64,
    completions: Vec<Completion>,
    /// What looks at the bytes of every expert read from the file ([`ExpertStore::check_values`]),
    /// and the experts it found beyond the range it checks, with their largest magnitude.
    values: Option<ValueCheck>,
    beyond: HashMap<(usize, u32), f32>,
    /// Per device: the uploads and the copies down that are on their way,
    /// each in the order of its stream.
    device_ops: Vec<[VecDeque<(u64, DeviceOp)>; 2]>,
    wants: Vec<Wanted>,
    /// Layers of the running step that miss something, since when, and what they waited
    /// for last (an index of [`WAITED_FOR`]).
    waits: Vec<(usize, Instant, usize)>,
    hybrid: Option<hybrid::Hybrid>,
    /// The experts the devices read where they lie in RAM (`far.rs`).
    far: far::Far,
    transit: Transit,
    /// The copies of the tier's ordinary memory that go through staging (`staged.rs`).
    staged: staged::Staged,
    pieces: Pieces,
    /// The running step's windows that verify drafts, and the rows left.
    windows: windows::Windows,
    /// What a read from the file that a step waits for takes, in
    /// milliseconds: a mean that follows the reads ([`READ_MS_GUESS`] before the first).
    read_ms: mean::Mean,
    /// The read-ahead of predicted picks of the running step and its bounds.
    ahead: ahead::Ahead,
    /// Per device, the VRAM its slots have lent (`scratch.rs`).
    scratch: Vec<Option<scratch::LentScratch>>,
    stats: StoreStats,
    /// Told of every shrink of the RAM tier ([`ExpertStore::on_shrink`]).
    on_shrink: Option<Box<dyn FnMut(RamShrink) + Send>>,
    /// The pieces of the VRAM tier's pools and what the tier may hold (`vram.rs`).
    vram_pieces: vram::VramPieces,
    on_vram_shrink: Option<Box<dyn FnMut(VramShrink) + Send>>,
    /// The slots moved between layers by value per byte, told now and then (`balance.rs`).
    balance: balance::BalanceLog,
    /// The experts the routers of the layers that are no drafter's picked in the running step,
    /// each counted once a layer, and their mean per layer and step: what an expert's share of
    /// the heat is multiplied by to give its picks a step (#211, `balance.rs`). A step of
    /// several rows picks more than a row's `top_k`.
    picks_now: u64,
    picks_per_step: f64,
    /// The store's model in the pool of the process's expert tiers, and the driver's
    /// ordinals of the store's devices (`pool.rs`).
    seat: Option<(Arc<PoolSeat>, Vec<u32>)>,
}

impl<D: SlotDevice> std::fmt::Debug for ExpertStore<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertStore")
            .field("layers", &self.layers.len())
            .field("step", &self.step)
            .field("wants", &self.wants.len())
            .field("reads", &self.reads.len())
            .finish_non_exhaustive()
    }
}

/// Where a pick that has no slot in VRAM is to come from, counted in `stats`
/// as a miss of that kind: `None` when its upload into VRAM runs already
/// (with its entry behind it; not one a promotion between steps runs,
/// `promoting`), otherwise what [`ram_source`] says.
fn classify_miss(
    vram: &SlotSet,
    ram: &SlotSet,
    stats: &mut StoreStats,
    expert: u32,
    promoting: bool,
) -> Option<Source> {
    if vram.is_loading(expert) && !promoting {
        stats.miss_on_its_way += 1;
        return None;
    }
    Some(ram_source(ram, stats, expert))
}

/// Where a pick that the VRAM tier does not bring is: in RAM, on its way into
/// RAM, or only in the file; counted in `stats` as a miss of that kind.
fn ram_source(ram: &SlotSet, stats: &mut StoreStats, expert: u32) -> Source {
    if ram.contains(expert) {
        stats.miss_from_ram += 1;
        Source::Ram
    } else if ram.is_loading(expert) {
        stats.miss_on_its_way += 1;
        Source::OnItsWay
    } else {
        stats.miss_from_disk += 1;
        Source::Disk
    }
}

/// [`ExpertStore::queue_guesses`] on the fields it takes, for code that holds a borrow of
/// others.
pub(super) fn guess_outside(
    guesses: &mut GuessQueue,
    vram: &[SlotSet],
    ram: &mut [SlotSet],
    layer: usize,
    experts: &[u32],
    step: u64,
) {
    let outside: Vec<u32> = experts
        .iter()
        .copied()
        .filter(|expert| !vram[layer].contains(*expert) && !vram[layer].is_loading(*expert))
        .collect();
    if !outside.is_empty() {
        guesses.guess(ram, layer, &outside, step);
    }
}

/// The bytes a matrix of `len` bytes takes in a slot of the tier in host memory, for files read
/// in blocks of `block` bytes: a read covers whole blocks, at most one more than the length
/// rounded up (the matrix need not start on a block). What the store lays its RAM slots out
/// with, for plans of memory made before it exists.
///
/// At least `RAM_MATRIX_ALIGN` bytes count as a block: a file system without direct reads is read
/// byte by byte (block 1), and kernels that read an expert where it lies in RAM (`far.rs`) need
/// its matrices as aligned as a slot of the device has them.
pub fn ram_matrix_bytes(len: usize, block: usize) -> usize {
    let block = block.max(RAM_MATRIX_ALIGN);
    len.next_multiple_of(block) + block
}

/// What the places of the matrices in the RAM tier are multiples of at least.
const RAM_MATRIX_ALIGN: usize = 64;

/// The fewest slots each layer has in each tier.
///
/// A decode step of `max_rows` rows can pick `max_rows * top_k` experts of a layer, and the
/// layer keeps `vram_reserve` slots free for experts that arrive before it runs: that many
/// slots in VRAM let every miss of a step be uploaded. Where the CPU computes what VRAM
/// cannot take ([`StoreConfig::cpu_serves`]) and a device's bytes do not hold that many for
/// each of its layers, its layers have as many as the bytes hold, at least a row's picks
/// ([`StoreConfig::vram_floor`]), and the RAM tier keeps a row's picks beyond them for the
/// CPU. A step of more rows takes the RAM slots of the experts the CPU has done for those it
/// still has to read (`poll_cpu`, #71), so the floors need not hold a step's picks: until
/// 2026-12-06 they did, and on a card of 4 GiB, whose layers held 8 slots each in VRAM, the
/// RAM tier of the 35B could not give up 5.8 GiB of a limit of 6 GiB, and a request found no
/// room for its K and V.
struct Floors {
    /// Per layer.
    vram: Vec<usize>,
    ram: Vec<usize>,
    /// A step's picks and the free slots.
    step: usize,
    /// A row's picks: the least a layer keeps where the CPU serves.
    least: usize,
}

impl Floors {
    fn new(config: &StoreConfig, layers: &[LayerSpec], budget: &[u64], n_experts: usize) -> Self {
        let step = config.slots_for(config.max_rows);
        let least = config.vram_floor().min(step);
        let device_floor: Vec<usize> = (0..budget.len())
            .map(|device| {
                let fit = Self::fit(config, layers, budget, device, n_experts);
                if config.cpu_serves && fit < step { fit.max(least) } else { step }
            })
            .collect();
        let vram: Vec<usize> = layers.iter().map(|s| device_floor[s.device]).collect();
        let ram = vram
            .iter()
            .map(|v| {
                let beyond = step.saturating_sub(*v);
                match config.cpu_serves {
                    true => beyond.min(config.top_k as usize),
                    false => beyond,
                }
                .max(2)
            })
            .collect();
        Self { vram, ram, step, least }
    }

    /// The slots each layer of `device` can have: the bytes of its budget over the bytes of a
    /// round of slots there (one for each of its layers, [`StoreConfig::drafter_rounds`] for a
    /// drafter's).
    fn fit(
        config: &StoreConfig,
        layers: &[LayerSpec],
        budget: &[u64],
        device: usize,
        n_experts: usize,
    ) -> usize {
        let round: u64 = layers
            .iter()
            .filter(|s| s.device == device)
            .map(|s| s.slot_bytes * config.weight(s) as u64)
            .sum();
        tier::rounds(budget.get(device).copied().unwrap_or(0), round, n_experts)
    }

    /// Why the VRAM tier cannot be planned: the first device whose bytes for slots (what is
    /// left beside the transit slots) do not hold the floor of each of its layers, with what
    /// it has and what it would need.
    fn vram_short(
        &self,
        config: &StoreConfig,
        layers: &[LayerSpec],
        budget: &[u64],
        n_experts: usize,
    ) -> String {
        let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
        let floor_of = |device: usize| {
            layers.iter().zip(&self.vram).find(|(s, _)| s.device == device).map_or(0, |(_, f)| *f)
        };
        let short = (0..budget.len()).find(|d| {
            Self::fit(config, layers, budget, *d, n_experts) < floor_of(*d).min(n_experts)
        });
        let Some(device) = short else {
            return format!(
                "the VRAM budgets do not hold {} slots per layer ({} rows of {} experts and {} \
                 free)",
                self.step, config.max_rows, config.top_k, config.vram_reserve
            );
        };
        let on: Vec<&LayerSpec> = layers.iter().filter(|s| s.device == device).collect();
        let round: u64 = on.iter().map(|s| s.slot_bytes).sum();
        let floor = floor_of(device);
        let why = if config.cpu_serves {
            format!(
                "each needs at least {floor} slots there, the {} experts a row picks (the CPU \
                 computes from RAM what a step of more rows picks beyond them)",
                config.top_k
            )
        } else {
            format!(
                "a step of {} rows picks up to {} experts of a layer, and every miss is uploaded, \
                 so each needs {floor} slots there ({} rows of {} and {} free)",
                config.max_rows,
                config.max_rows * config.top_k,
                config.max_rows,
                config.top_k,
                config.vram_reserve
            )
        };
        format!(
            "device {device} has {:.0} MiB for the slots of experts, room for {} slots in each of \
             the {} layers of experts it holds ({:.1} MiB a slot on average); {why}: {:.0} MiB",
            mib(budget.get(device).copied().unwrap_or(0)),
            Self::fit(config, layers, budget, device, n_experts),
            on.len(),
            mib(round) / on.len().max(1) as f64,
            mib(round * floor as u64)
        )
    }

    /// Why the RAM tier cannot be planned, with what its floors need.
    fn ram_short(
        &self,
        config: &StoreConfig,
        layers: &[LayerSpec],
        ram_layers: &[(usize, u64)],
        budget: u64,
    ) -> String {
        let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
        let needed: u64 = ram_layers
            .iter()
            .zip(&self.ram)
            .map(|((_, stride), floor)| stride * *floor as u64)
            .sum();
        let short =
            layers.iter().zip(&self.vram).zip(&self.ram).find(|((_, v), _)| **v < self.step);
        match short {
            Some(((spec, vram), ram)) => format!(
                "the RAM budget ({:.0} MiB for the tier of experts) does not hold the slots the \
                 CPU needs: device {} holds {vram} slots per layer in VRAM, fewer than the {} a \
                 step of {} rows can pick with the free ones, and the CPU computes the rest from \
                 RAM, so each of those layers needs {ram} slots in RAM ({:.0} MiB in all; a row \
                 alone needs {} in VRAM)",
                mib(budget),
                spec.device,
                self.step,
                config.max_rows,
                mib(needed),
                self.least
            ),
            None => format!(
                "the RAM budget ({:.0} MiB for the tier of experts) does not hold 2 slots per \
                 layer ({:.0} MiB)",
                mib(budget),
                mib(needed)
            ),
        }
    }
}

impl StorePlan {
    /// Works out the slots of a store: every layer of `map` is described by
    /// `layers`, `reader` reads the files of the model the map was made
    /// from, and `profile` is what is known of the routing (a recorded
    /// profile, or the heat of an earlier run).
    ///
    /// # Errors
    ///
    /// A layer without experts, layers that differ in their number of
    /// experts, and budgets that do not hold the fewest slots a step needs.
    pub fn new(
        config: StoreConfig,
        map: &ExpertMap,
        reader: &Reader,
        layers: &[LayerSpec],
        profile: Option<&ExpertHeat>,
    ) -> Result<StorePlan, StoreError> {
        let plan_error = |text: String| StoreError::Plan(text);
        let n_experts =
            map.n_experts(0).ok_or_else(|| plan_error("layer 0 has no experts".into()))?;
        let block = reader.files().iter().map(|f| f.block as usize).max().unwrap_or(1).max(1);
        let mut geometry = Vec::with_capacity(layers.len());
        let mut ram_layers = Vec::with_capacity(layers.len());
        for (layer, spec) in layers.iter().enumerate() {
            let ranges: Vec<_> = map
                .ranges(layer, 0)
                .ok_or_else(|| plan_error(format!("layer {layer} has no experts")))?
                .collect();
            if ranges.len() != 3 || map.n_experts(layer) != Some(n_experts) {
                return Err(plan_error(format!(
                    "layer {layer}: {} tensors and {:?} experts; a layer has gate, up and down and \
                     {n_experts} experts",
                    ranges.len(),
                    map.n_experts(layer)
                )));
            }
            let mut lens = [0; 3];
            let mut ram_bases = [0; 3];
            let mut at = 0;
            for (part, range) in ranges.iter().enumerate() {
                lens[part] = range.len;
                ram_bases[part] = at;
                at += ram_matrix_bytes(range.len, block);
            }
            if spec.offsets[2] + lens[2] as u64 > spec.slot_bytes {
                return Err(plan_error(format!("layer {layer}: the matrices do not fit the slot")));
            }
            geometry.push(Geometry {
                device: spec.device,
                device_pool: 0,
                offsets: spec.offsets,
                lens,
                ram_bases,
                drafter: spec.drafter,
            });
            ram_layers.push((0usize, at as u64));
        }
        let flat = vec![0.0f32; n_experts];
        let heat: Vec<&[f32]> =
            (0..layers.len()).map(|l| profile.map_or(flat.as_slice(), |p| p.layer(l))).collect();
        let vram_layers: Vec<(usize, u64)> =
            layers.iter().map(|s| (s.device, s.slot_bytes)).collect();
        // Transit and staging come out of the budgets of the tiers. A drafter's layer never
        // misses, so its slots (often in more bits than the model's) do not size them.
        let mut transit =
            TransitPlan { pools: vec![None; config.vram_bytes.len()], ..TransitPlan::default() };
        let mut vram_budget = config.vram_bytes.clone();
        for (device, budget) in vram_budget.iter_mut().enumerate() {
            let slots = config.transit_slots.get(device).copied().unwrap_or(0);
            let stride = layers
                .iter()
                .filter(|s| s.device == device && !s.drafter)
                .map(|s| s.slot_bytes)
                .max();
            if let (true, Some(stride)) = (slots > 0, stride) {
                // The transit pool is one buffer, under the device's largest (#322).
                let most = config.largest_buffer(device) / stride.max(1);
                let slots = u32::try_from(u64::from(slots).min(most)).unwrap_or(slots);
                *budget = budget.checked_sub(stride * u64::from(slots)).ok_or_else(|| {
                    plan_error(format!(
                        "the VRAM budget of device {device} does not hold {slots} transit slots"
                    ))
                })?;
                transit.pools[device] = Some((0, stride, slots));
            }
        }
        transit.stage_slots = config.staging_slots;
        transit.stage_bytes = ram_layers
            .iter()
            .zip(layers)
            .filter(|(_, spec)| !spec.drafter)
            .map(|((_, bytes), _)| *bytes as usize)
            .max()
            .unwrap_or(0);
        if config.ram_visible < config.ram_bytes {
            // The tier goes on past what the devices reach: its copies need staging, also on a
            // device without wide steps, which has no transit.
            let largest = ram_layers.iter().map(|(_, bytes)| *bytes as usize).max().unwrap_or(0);
            transit.stage_slots = staged::staging(&transit, largest, config.ram_visible);
        }
        let ram_budget =
            config.ram_bytes.checked_sub(transit.stage_len() as u64).ok_or_else(|| {
                plan_error(format!(
                    "the RAM budget does not hold {} staging slots",
                    config.staging_slots
                ))
            })?;
        let floors = Floors::new(&config, layers, &vram_budget, n_experts);
        let weights: Vec<usize> = layers.iter().map(|s| config.weight(s)).collect();
        let vram = Tier::plan(
            n_experts,
            &vram_layers,
            &vram_budget,
            &config.largest_buffer,
            &floors.vram,
            &weights,
            (&heat, &[]),
        )
        .ok_or_else(|| plan_error(floors.vram_short(&config, layers, &vram_budget, n_experts)))?;
        // The tier in RAM by the experts VRAM does not hold (#211).
        let above: Vec<usize> = (0..layers.len()).map(|l| vram.slots(l)).collect();
        let ram = Tier::plan(
            n_experts,
            &ram_layers,
            &[ram_budget],
            &[],
            &floors.ram,
            &weights,
            (&heat, &above),
        )
        .ok_or_else(|| plan_error(floors.ram_short(&config, layers, &ram_layers, ram_budget)))?;
        let mut vram = vram;
        for set in &mut vram.sets {
            set.keep_picks();
        }
        let layout = Layout::new(&ram.pools, config.ram_piece, transit.stage_len());
        transit.stage_base = layout.stage_base;
        for (device, pool) in transit.pools.iter_mut().enumerate() {
            if let Some((index, _, _)) = pool {
                *index = vram.pools.iter().filter(|p| p.place == device).count();
            }
        }

        for (layer, g) in geometry.iter_mut().enumerate() {
            let pool = vram.pool_of[layer];
            g.device_pool =
                vram.pools[..pool].iter().filter(|p| p.place == vram.pools[pool].place).count();
        }
        Ok(StorePlan { config, n_experts, block, layers: geometry, vram, ram, transit, layout })
    }
}

impl<D: SlotDevice> ExpertStore<D> {
    /// A store over the slots of `plan`: `devices[d]` has the pools
    /// [`StorePlan::device_pools`] names for device `d` and empty tables,
    /// `region` at least [`StorePlan::ram_bytes`] bytes aligned to
    /// [`StorePlan::block`]. `map` and `reader` are the ones the plan was
    /// made with.
    pub fn new(
        plan: StorePlan,
        map: ExpertMap,
        reader: Reader,
        devices: Vec<D>,
        region: HostRegion,
    ) -> Result<Self, StoreError> {
        let StorePlan { config, n_experts, block, layers, vram, ram, transit, layout } = plan;
        let mut region = region;
        let needed = layout.len;
        // A piece with memory of its own (the driver's, #438) lies on a page of its own, so a
        // read buffer is as aligned as its offset in the region says, for any block up to a page.
        let aligned = if region.in_place() {
            (region.ptr().as_ptr() as usize).is_multiple_of(block)
        } else {
            block <= 4096
        };
        if region.len() < needed || !aligned {
            return Err(StoreError::Plan(format!(
                "the RAM region has {} bytes at {:p}; the tier and staging need {needed} aligned \
                 to {block}{}",
                region.len(),
                region.ptr(),
                if region.in_place() {
                    ""
                } else {
                    " (its pieces have memory of their own, which starts on a page)"
                },
            )));
        }
        if let Some(missing) =
            (0..layers.len()).map(|l| layers[l].device).find(|d| *d >= devices.len())
        {
            return Err(StoreError::Plan(format!("no device {missing} was given")));
        }
        let heat = ExpertHeat::new(layers.len(), n_experts, config.heat_decay);
        let ram_skip = ram.pools.iter().map(|p| vec![[0; 3]; p.slots as usize]).collect();
        region.cut(&layout.spans);
        let pieces = Pieces::new(layout, &ram);
        let mut store = Self {
            ram_worth: ExpertHeat::new(layers.len(), n_experts, 1.0),
            worth_stale: vec![true; layers.len()],
            learning: true,
            guesses: GuessQueue::new(),
            ram_skip,
            step: 0,
            in_step: false,
            drafting: false,
            step_began: None,
            phase: vec![Phase::Passed; layers.len()],
            reads: HashMap::new(),
            next_read: 0,
            completions: Vec::new(),
            values: None,
            beyond: HashMap::new(),
            device_ops: devices.iter().map(|_| [VecDeque::new(), VecDeque::new()]).collect(),
            wants: Vec::new(),
            waits: Vec::new(),
            hybrid: None,
            far: far::Far::new(devices.len(), layers.len(), n_experts, config.top_k as usize),
            transit: Transit::new(transit),
            staged: staged::Staged::new(devices.len()),
            pieces,
            windows: windows::Windows::default(),
            read_ms: mean::Mean::default(),
            ahead: ahead::Ahead::new(&layers, &reader),
            scratch: devices.iter().map(|_| None).collect(),
            stats: StoreStats::default(),
            on_shrink: None,
            vram_pieces: vram::VramPieces::default(),
            on_vram_shrink: None,
            balance: balance::BalanceLog::default(),
            picks_now: 0,
            picks_per_step: f64::from(config.top_k),
            seat: None,
            block,
            config,
            map,
            reader,
            devices,
            region,
            layers,
            vram,
            ram,
            heat,
        };
        store.pieces.ordinary = store.can_stage();
        store.settle_pieces()?;
        store.settle_vram_pieces()?;
        Ok(store)
    }

    /// The device side of device `device`.
    pub fn device(&self, device: usize) -> &D {
        &self.devices[device]
    }

    pub fn device_mut(&mut self, device: usize) -> &mut D {
        &mut self.devices[device]
    }

    /// The layers of the store.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// The device that runs `layer` and the layer's pool among that device's.
    pub fn place(&self, layer: usize) -> (usize, usize) {
        (self.layers[layer].device, self.layers[layer].device_pool)
    }

    /// The slots `layer` has in VRAM and in RAM.
    pub fn slots(&self, layer: usize) -> (usize, usize) {
        (self.vram.slots(layer), self.ram.slots(layer))
    }

    /// Whether `layer` is a drafter's ([`LayerSpec::drafter`]).
    pub fn is_drafter(&self, layer: usize) -> bool {
        self.layers[layer].drafter
    }

    /// Whether `expert` of `layer` is usable in a VRAM slot, as far as the
    /// store has seen the device confirm.
    pub fn in_vram(&self, layer: usize, expert: u32) -> bool {
        self.vram.sets[layer].contains(expert)
    }

    /// Whether `expert` of `layer` is in a VRAM slot on loan: uploaded for a
    /// step that missed it, its slot the first to be taken again.
    pub fn on_loan(&self, layer: usize, expert: u32) -> bool {
        self.vram.sets[layer].is_loaned(expert)
    }

    /// The experts on loan in VRAM, over all layers.
    pub fn loans(&self) -> usize {
        self.vram.sets.iter().map(|set| set.loans().count()).sum()
    }

    /// The slot of the layer's pool (the number the slot table holds, counted
    /// from the first slot of the pool) that `expert` of `layer` is usable in.
    pub fn vram_slot(&self, layer: usize, expert: u32) -> Option<u32> {
        self.vram.sets[layer].slot(expert).map(|local| self.vram.slot(layer, local))
    }

    /// Whether `expert` of `layer` is in the RAM tier.
    pub fn in_ram(&self, layer: usize, expert: u32) -> bool {
        self.ram.sets[layer].contains(expert)
    }

    /// Sets `out[e]` to 1 for every expert of `layer` that VRAM or the RAM
    /// tier holds or has on its way, and leaves the others as they are: a pick
    /// of such an expert needs no read from the file. The router's pruning
    /// reads this.
    pub fn mark_present(&self, layer: usize, out: &mut [u8]) {
        self.vram.sets[layer].mark_present(out);
        self.ram.sets[layer].mark_present(out);
    }

    pub fn heat(&self) -> &ExpertHeat {
        &self.heat
    }

    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    pub fn stats(&self) -> &StoreStats {
        &self.stats
    }

    /// The counters since the last call, which starts them again.
    pub fn take_stats(&mut self) -> StoreStats {
        std::mem::take(&mut self.stats)
    }

    /// Experts a step waits for that are not in their slot yet.
    pub fn waiting(&self) -> usize {
        self.wants.len() + self.cpu_waiting()
    }

    /// Whether every expert the running step's record of `layer` misses has been handed to
    /// the device: its upload and its table entry are enqueued on the device's upload stream
    /// (or have run), or the CPU has computed it and its sums are enqueued on the stream of
    /// replies. Work that waits for both streams from now on
    /// ([`Slots::hand_over`](device::Slots::hand_over)) finds every pick of the layer in a slot
    /// or claimed and summed. This is what a device that cannot wait for an expert inside a
    /// step waits for before it enqueues the layer's experts (`ares_gpu::ExpertHandoff::Split`,
    /// #214). A promotion on its way has no entry before it lands; an expert read where it lies
    /// in RAM is not the device's until its record is published.
    pub fn misses_handed(&self, layer: usize) -> bool {
        if self.cpu_is_open(layer) {
            return false;
        }
        let vram = &self.vram.sets[layer];
        let promoting = |expert: u32| self.promotion_on_its_way(layer, expert);
        self.wants.iter().filter(|w| w.layer == layer).all(|w| {
            !w.cpu
                && !w.far
                && (vram.contains(w.expert) || (vram.is_loading(w.expert) && !promoting(w.expert)))
        })
    }

    /// What the store still has on its way: the layers of its reads from the file, the
    /// layers of the copies queued for a device, and for each device how many copies wait.
    pub fn on_its_way(&self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut reads: Vec<usize> = self.reads.values().map(|op| op.layer).collect();
        reads.sort_unstable();
        let mut copy_layers = Vec::new();
        let mut copies = Vec::with_capacity(self.device_ops.len());
        for queues in &self.device_ops {
            let mut count = 0;
            for &(_, op) in queues.iter().flatten() {
                let layer = match op {
                    DeviceOp::Upload { layer, .. }
                    | DeviceOp::Promotion { layer, .. }
                    | DeviceOp::Demote { layer, .. } => layer,
                };
                copy_layers.push(layer);
                count += 1;
            }
            copies.push(count);
        }
        copy_layers.sort_unstable();
        (reads, copy_layers, copies)
    }

    /// Whether nothing is on its way: no read, no copy, nothing wanted.
    pub fn is_settled(&self) -> bool {
        self.wants.is_empty()
            && self.reads.is_empty()
            && self.guesses.is_empty()
            && self.device_ops.iter().flatten().all(VecDeque::is_empty)
            && self.cpu_is_settled()
            && !self.transit.is_busy()
    }

    /// A step starts: its routers have not run. Call it before the step is
    /// enqueued, and make the step's streams wait for what the store has
    /// enqueued so far (`CudaSlots::fence`).
    pub fn begin_step(&mut self) -> Result<(), StoreError> {
        // What the RAM tier took in between the steps (a fill, the copies down of the step
        // before) is read where it lies from this step on.
        self.far_settle()?;
        self.far_find_complete();
        self.in_step = true;
        self.step_began = Some(Instant::now());
        self.phase.fill(Phase::Ahead);
        self.windows.set(&[], None);
        self.cpu_begin_step();
        self.transit_begin_step();
        self.ahead_begin_step();
        Ok(())
    }

    /// The windows of the step just begun that verify drafts, as (first row,
    /// rows), and what each row of the step is worth in milliseconds
    /// (`worth[row]`, the step record's row worth). A row past the first of a
    /// window waits for the file only while it is worth the wait: an expert
    /// in no tier but the file that only such rows pick is read for them while
    /// the rows it would leave behind are worth more than the read costs the
    /// layer (`windows.rs`); otherwise they and the rows after them in their
    /// window are left without it ([`ExpertStore::rows_left`]). Without
    /// `worth` no row is left. Only a store with a CPU half leaves anything
    /// (the CPU claims the expert and adds nothing).
    pub fn set_windows(&mut self, windows: &[(u32, u32)], worth: Option<&[f32]>) {
        self.windows.set(windows, worth);
    }

    /// The rows of the running or last step, a bit each, whose results are
    /// not what the rows would give alone: the rows of a window from the
    /// first that was left without an expert on.
    pub fn rows_left(&self) -> u32 {
        self.windows.left()
    }

    /// The route record of `layer` of the running step has arrived: `picks`
    /// are the distinct experts its rows use. Returns how many of them are
    /// not in a slot; the store has started to bring those, and the step
    /// waits for them on the device.
    pub fn routed(&mut self, layer: usize, picks: &[u32]) -> Result<usize, StoreError> {
        self.open_layer(layer, picks);
        self.demand(layer, picks)
    }

    /// The route record of `layer` has arrived with `picks`: the layers
    /// before it have passed, the heat learns the picks, the guesses and
    /// what was read ahead for the layer are done with, and the tiers keep
    /// the picks until the step is over.
    fn open_layer(&mut self, layer: usize, picks: &[u32]) {
        for phase in &mut self.phase[..layer] {
            *phase = Phase::Passed;
        }
        self.phase[layer] = Phase::Open;
        if self.learning {
            self.heat.record(layer, picks);
        }
        if !self.layers[layer].drafter {
            self.picks_now += picks.len() as u64;
        }
        self.guesses.forget_layer(layer);
        self.ahead_routed(layer, picks);
        self.worth_stale[layer] = true;
        self.vram.sets[layer].routed(picks, self.step);
        self.ram.sets[layer].routed(picks, self.step);
    }

    /// The kernels that compute `experts` of `layer` in the running step have ended: the
    /// step needs them no more, so they give way before the experts of later requests of
    /// the same layer (a wide step asks for a layer's misses in batches). Without this a
    /// batch could only take the room the step has not claimed yet, and would evict its own
    /// members when the claimed experts make up the rest.
    pub fn finished(&mut self, layer: usize, experts: &[u32]) {
        for expert in experts {
            self.vram.sets[layer].unprotect(*expert);
        }
    }

    /// The experts of `layer` that the kernels enqueued next need, with
    /// everything else of the layer free to give way.
    fn demand(&mut self, layer: usize, picks: &[u32]) -> Result<usize, StoreError> {
        let now = Instant::now();
        let mut missing = 0;
        for expert in picks {
            self.stats.picks += 1;
            if self.vram.sets[layer].contains(*expert) {
                self.stats.hits += 1;
                continue;
            }
            let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
            let source = classify_miss(vram, ram, &mut self.stats, *expert, false)
                .unwrap_or(Source::OnItsWay);
            self.wants.push(Wanted {
                layer,
                expert: *expert,
                since: now,
                source,
                cpu: false,
                loan: false,
                far: false,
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

    /// A step that only drafts begins (`on`) or has ended on the devices. Its links route a
    /// drafter's layer on the device and read the slots the table names then, so while it
    /// runs nothing of such a layer is evicted, no fill starts and the VRAM tier gives up no
    /// piece ([`ExpertStore::shrink_vram`]).
    pub fn drafting(&mut self, on: bool) {
        if on && self.drafter_on_loan() {
            self.stats.drafting_on_loan += 1;
        }
        self.drafting = on;
    }

    /// Queues `experts` of `layer`, likeliest first, as guesses for the step
    /// beginning: the experts a drafted token is likely to pick, read ahead
    /// while the step that verifies it runs. Only the route memory of the
    /// model calls it, after the store's step has begun and before its routers
    /// run; nothing happens while the store does not learn.
    pub fn guess_experts(&mut self, layer: usize, experts: &[u32]) {
        if self.learning
            && self.layers.get(layer).is_some_and(|layer| !layer.drafter)
            && !experts.is_empty()
        {
            self.queue_guesses(layer, experts, self.step);
        }
    }

    /// Queues `experts` of `layer` for a read into RAM in step `step`, likeliest first, less
    /// what VRAM holds or is loading: a guess exists to bring an expert to where a step can
    /// take it, and a step takes such an expert from VRAM. Without this the drive read them
    /// for nothing (on the 35B IQ3, 7607 of 8202 reads on a guess), in front of the rows of
    /// the token table that every round waits for.
    pub(super) fn queue_guesses(&mut self, layer: usize, experts: &[u32], step: u64) {
        guess_outside(&mut self.guesses, &self.vram.sets, &mut self.ram.sets, layer, experts, step);
    }

    /// The links of a step that only drafted picked `counts[e]` times expert `e` of the
    /// drafter's layer `layer` ([`LayerSpec::drafter`]), computed or left out: heat of the
    /// layer, by which the steps after promote its experts into VRAM; and what no tier holds
    /// is read into RAM, the most picked first, as a guess (into room nobody uses), from where
    /// a promotion can take it. Without this the layer could bring in nothing while steps run:
    /// it never misses.
    pub fn drafter_picked(&mut self, layer: usize, counts: &[u32]) {
        if !self.learning || !self.layers[layer].drafter {
            return;
        }
        self.record_counts(layer, counts, 1.0);
        let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
        let mut outside: Vec<(u32, u32)> = counts
            .iter()
            .enumerate()
            .map(|(expert, n)| (expert as u32, *n))
            .filter(|(expert, n)| {
                *n > 0
                    && !vram.contains(*expert)
                    && !vram.is_loading(*expert)
                    && !ram.contains(*expert)
                    && !ram.is_loading(*expert)
            })
            .collect();
        if outside.is_empty() {
            return;
        }
        outside.sort_by_key(|(expert, n)| (std::cmp::Reverse(*n), *expert));
        let experts: Vec<u32> = outside.into_iter().map(|(expert, _)| expert).collect();
        self.queue_guesses(layer, &experts, self.step + 1);
    }

    /// Adds routing to the heat: `counts[e]` rows of `layer` went to expert
    /// `e`, each weighing `weight`.
    pub fn record_counts(&mut self, layer: usize, counts: &[u32], weight: f32) {
        if self.learning {
            self.heat.record_counts(layer, counts, weight);
            self.worth_stale[layer] = true;
        }
    }

    /// The running step has ended on the devices. Guesses for it are over,
    /// heat ages, and every layer gets its free slots back.
    pub fn end_step(&mut self) -> Result<(), StoreError> {
        let step_ms = self.step_began.take().map(|began| began.elapsed().as_secs_f64() * 1e3);
        self.cpu_end_step(step_ms);
        self.in_step = false;
        self.phase.fill(Phase::Passed);
        self.ahead_end_step(step_ms);
        self.step += 1;
        self.stats.steps += 1;
        self.tally_picks();
        // Memory the machine wants back goes before anything new is started
        // (unlocked once the step has ended on every device). What the tier
        // may take again its owner locks between steps ([`ExpertStore::grow_ram`]):
        // a lock waits for no step to run. A tier that found nothing to give
        // tries again after every step: what was busy then may be free now.
        self.retry_floor();
        self.shrink_ram(elastic::STEP_WAIT)?;
        // The same for the VRAM tier on every device whose memory other
        // programs want.
        for device in 0..self.devices.len() {
            if let Some(floor) = self.vram_pieces_floor_mut(device) {
                *floor = false;
            }
            self.shrink_vram(device, elastic::STEP_WAIT)?;
        }
        if self.learning
            && let Some((seat, _)) = &self.seat
        {
            seat.stepped();
        }
        if self.learning
            && self.config.decay_every > 0
            && self.step.is_multiple_of(self.config.decay_every)
        {
            self.heat.decay();
            self.worth_stale.fill(true);
            self.tell_floors();
        }
        if self.config.rebalance_every > 0 && self.step.is_multiple_of(self.config.rebalance_every)
        {
            self.rebalance()?;
        }
        if self.serve() == Serve::Stream {
            // All removals first, then the copies down: the next step waits
            // for the removals only.
            let mut evicted = Vec::new();
            for layer in 0..self.layers.len() {
                self.refill_reserve(layer, &mut evicted)?;
            }
            for (layer, expert, slot) in evicted {
                self.demote(layer, expert, slot)?;
            }
        } else {
            // With a CPU half no miss needs a free slot: what moves into
            // VRAM is what the heat says, and it moves now.
            self.promote_hot()?;
        }
        self.poll()
    }

    /// Moves the work on: takes finished reads and copies, starts uploads
    /// and reads for what is wanted. Call it whenever the owner's loop comes
    /// around; it never waits.
    pub fn poll(&mut self) -> Result<(), StoreError> {
        // Memory of the VRAM tier whose slots have been moved out goes back.
        self.settle_vram()?;
        // Reads that finished.
        self.reader.poll(&mut self.completions);
        for done in std::mem::take(&mut self.completions) {
            let Some(op) = self.reads.get_mut(&read_of(done.key)) else {
                self.transit_read_done(done.key, done.result.is_err());
                continue;
            };
            op.parts_left -= 1;
            op.failed |= done.result.is_err();
            if op.parts_left > 0 {
                continue;
            }
            let Some(op) = self.reads.remove(&read_of(done.key)) else { continue };
            if op.ahead {
                self.ahead_read_done(read_of(done.key), op.layer, op.expert, op.failed);
            }
            if op.failed {
                // A read ahead that the layer's record did not need was cancelled. A
                // want of the expert reads it again by itself below.
                self.stats.failed_reads += u64::from(!op.ahead || op.demand);
                self.ram.sets[op.layer].abort(&op.swap);
            } else {
                self.ram.sets[op.layer].commit(&op.swap);
                let (pool, slot) =
                    (self.ram.pool_of[op.layer], self.ram.slot(op.layer, op.swap.slot));
                let skips = self.ram_skip[pool][slot as usize];
                let parts = [0, 1, 2].map(|part| {
                    // SAFETY: the read buffer of the part, past its skip, in the region.
                    unsafe { self.ram_part(op.layer, op.swap.slot, part).add(skips[part] as usize) }
                        .cast_const()
                });
                self.check_read(op.layer, op.expert, parts);
                if op.demand {
                    let ms = op.since.elapsed().as_secs_f64() * 1e3;
                    self.stats.demand_read_ms += ms;
                    self.read_ms.add(ms);
                }
            }
        }

        // What an upload took goes into the cost model, whoever asked for it: a step, a
        // promotion, or transit.
        for device in 0..self.devices.len() {
            if let Some((time, bytes)) = self.devices[device].uploaded()?
                && let Some(model) = self.cost_model_mut()
            {
                model.record_upload(device, bytes, time);
            }
        }

        // Copies the devices have done.
        for device in 0..self.devices.len() {
            while let Some((mark, op)) = self.device_ops[device][0].front().copied() {
                if !self.devices[device].passed(mark)? {
                    break;
                }
                self.device_ops[device][0].pop_front();
                match op {
                    DeviceOp::Upload { layer, swap } => {
                        self.vram.sets[layer].commit(&swap);
                        // The copy in RAM has done its work: it may give
                        // way to the next read.
                        self.ram.sets[layer].release(swap.load);
                        self.ram.sets[layer].unprotect(swap.load);
                        self.worth_stale[layer] = true;
                        self.upload_done(device, None);
                    }
                    DeviceOp::Promotion { layer, swap } => {
                        self.upload_done(device, Some((layer, swap)));
                    }
                    DeviceOp::Demote { .. } => unreachable!("a copy down is in the other queue"),
                }
            }
            self.settle_down(device)?;
        }

        // What is wanted: done, or one stage further.
        let mut at = 0;
        while at < self.wants.len() {
            let want = self.wants[at];
            let (layer, expert) = (want.layer, want.expert);
            if want.far {
                // The kernels wait for its record in RAM, or for a slot a promotion brings.
                if self.vram.sets[layer].contains(expert)
                    || self.far_publish(layer, expert, true)?
                {
                    let ms = want.since.elapsed().as_secs_f32() * 1e3;
                    self.stats.miss_ms.push(ms);
                    if want.source == Source::Disk {
                        self.stats.disk_miss_ms.push(ms);
                    }
                    if let Some(wait) = self.waits.iter_mut().find(|w| w.0 == layer) {
                        wait.2 = want.source.waited();
                    }
                    self.stats.far_reads += 1;
                    self.wants.swap_remove(at);
                    continue;
                }
                if self.ram.sets[layer].is_loading(expert) {
                    self.hurry(layer, expert);
                } else {
                    self.read_demanded(layer, expert)?;
                }
                at += 1;
                continue;
            }
            if want.cpu {
                // The CPU waits for its bytes in RAM, nothing else.
                if self.ram.sets[layer].contains(expert) {
                    self.late_job(layer, expert)?;
                    self.wants.swap_remove(at);
                    continue;
                }
                if self.ram.sets[layer].is_loading(expert) {
                    self.hurry(layer, expert);
                } else {
                    self.read_demanded(layer, expert)?;
                }
                at += 1;
                continue;
            }
            if self.vram.sets[layer].contains(expert) {
                let ms = want.since.elapsed().as_secs_f32() * 1e3;
                self.stats.miss_ms.push(ms);
                if let Some(wait) = self.waits.iter_mut().find(|w| w.0 == layer) {
                    wait.2 = want.source.waited();
                }
                match want.source {
                    Source::Disk => self.stats.disk_miss_ms.push(ms),
                    Source::Ram => self.stats.ram_miss_ms.push(ms),
                    Source::OnItsWay => {}
                }
                self.wants.swap_remove(at);
                continue;
            }
            if !self.vram.sets[layer].is_loading(expert) {
                if self.ram.sets[layer].contains(expert) {
                    self.promote(layer, expert, want.loan)?;
                } else if self.ram.sets[layer].is_loading(expert) {
                    self.hurry(layer, expert);
                } else {
                    self.read_demanded(layer, expert)?;
                }
            }
            at += 1;
        }

        // Guesses, while lanes are free. Reads ahead of a router keep within bounds of their
        // own (`ahead.rs`).
        let lanes = self.config.read_lanes;
        while self.reads.len() < lanes && !self.guesses.is_empty() && !self.pieces.shrinking {
            for layer in 0..self.layers.len() {
                self.refresh_worth(layer);
            }
            let ahead = &self.ahead;
            let vram = &self.vram.sets;
            let Some(started) = self.guesses.start_where(
                &mut self.ram.sets,
                &self.ram_worth,
                self.step,
                // An expert that VRAM took since it was guessed is not read, and is not kept.
                &mut |layer, expert| {
                    if vram[layer].contains(expert) || vram[layer].is_loading(expert) {
                        Verdict::Drop
                    } else {
                        ahead.may_start(layer, expert).map_or(Verdict::Wait, Verdict::Start)
                    }
                },
            ) else {
                break;
            };
            self.read(started.layer, started.swap, false)?;
        }

        self.poll_cpu()?;
        self.poll_transit()?;

        // Layers that have everything they missed.
        let mut at = 0;
        while at < self.waits.len() {
            let (layer, since, last) = self.waits[at];
            if self.wants.iter().any(|w| w.layer == layer) || self.cpu_is_open(layer) {
                at += 1;
            } else {
                let ms = since.elapsed().as_secs_f64() * 1e3;
                self.stats.wait_ms += ms;
                self.stats.wait_last_ms[last] += ms;
                self.stats.waits_last[last] += 1;
                self.waits.swap_remove(at);
            }
        }
        Ok(())
    }

    /// The counters of the reader of the model file: reads, bytes and latencies by class.
    pub fn reader_stats(&self) -> ares_io::Stats {
        self.reader.stats()
    }

    /// Whether a slot of `layer` may be emptied now: no kernel can be
    /// reading an expert the step did not pick.
    fn can_evict(&self, layer: usize) -> bool {
        if self.drafting && self.layers[layer].drafter {
            return false;
        }
        !self.in_step || self.phase[layer] != Phase::Ahead
    }

    fn refresh_worth(&mut self, layer: usize) {
        if !std::mem::take(&mut self.worth_stale[layer]) {
            return;
        }
        let vram = &self.vram.sets[layer];
        let beyond = &self.beyond;
        let worth = self.ram_worth.layer_mut(layer);
        worth.copy_from_slice(self.heat.layer(layer));
        for (expert, worth) in worth.iter_mut().enumerate() {
            if beyond.contains_key(&(layer, expert as u32)) {
                // An expert beyond the range of f16: a wide step gives it to the CPU's share,
                // which reads it from here whether or not VRAM holds it (#166). Its copy is
                // worth more than any copy of an expert that VRAM holds, and than an expert
                // without heat.
                *worth = worth.max(2.0 * fill::EMPTY_WORTH);
            } else if vram.contains(expert as u32) {
                // Below everything VRAM does not hold, and among the copies
                // the hottest first: VRAM will keep that expert longest, so
                // its copy here is needed last.
                *worth = 1e-6 / (1.0 + *worth);
            }
        }
    }

    /// The address of matrix `part` of the expert in RAM slot `local` of
    /// `layer`: the start of its read buffer.
    fn ram_part(&self, layer: usize, local: u32, part: usize) -> *mut u8 {
        let at = self.ram_offset(layer, local, part);
        let len = ram_matrix_bytes(self.layers[layer].lens[part], self.block);
        // The offset is inside the region: the plan sized the pools and `new` checked the
        // region against it.
        self.region.at(at, len)
    }

    /// Has every expert read from the file from now on looked at by `check` (its layer and
    /// the bytes of its three matrices, in the order of the [`ExpertMap`]'s tensors), which
    /// returns the largest magnitude of a weight when the expert is beyond a range a kernel
    /// holds (#76: the many-row kernels hold a float expert's weights as f16).
    /// [`ExpertStore::beyond_range`] says what it found. One pass over the bytes of each read,
    /// for the layers whose experts `check` looks at; the others return at once.
    pub fn check_values(&mut self, check: ValueCheck) {
        self.values = Some(check);
    }

    /// The largest magnitude of a weight of `expert` of `layer` when [`ExpertStore::check_values`]
    /// found it beyond its range when the expert was read; `None` otherwise, and for an
    /// expert that has not been read.
    pub fn beyond_range(&self, layer: usize, expert: u32) -> Option<f32> {
        self.beyond.get(&(layer, expert)).copied()
    }

    /// Looks at the bytes of an expert that a read brought, at `parts` (its three matrices).
    fn check_read(&mut self, layer: usize, expert: u32, parts: [*const u8; 3]) {
        let Some(check) = &self.values else { return };
        let Some(ranges) = self.map.ranges(layer, expert as usize) else { return };
        let lens: Vec<usize> = ranges.map(|range| range.len).collect();
        if lens.len() != 3 {
            return;
        }
        // SAFETY: each part holds its matrix's bytes, which the read just brought and nothing
        // writes until the slot is given to another read.
        let bytes =
            [0, 1, 2].map(|part| unsafe { std::slice::from_raw_parts(parts[part], lens[part]) });
        if let Some(largest) = check(layer, bytes) {
            self.beyond.insert((layer, expert), largest);
            self.worth_stale[layer] = true;
        }
    }

    /// Submits the read of `expert` of `layer` from the file, as `class`: its
    /// three matrices into `parts`. Returns the read's number, the bytes it
    /// reads (whole blocks of the drive) and how far into each buffer its
    /// matrix starts; `None` when the layer has no such expert.
    ///
    /// # Safety
    ///
    /// Each of `parts` holds a part of the store's slot size, and nothing
    /// reads or writes it until the read has come back.
    unsafe fn submit_expert_read(
        &mut self,
        layer: usize,
        expert: u32,
        class: Class,
        parts: &[*mut u8],
    ) -> Result<Option<(u64, u64, [u32; 3])>, StoreError> {
        let Some(ranges) = self.map.ranges(layer, expert as usize) else { return Ok(None) };
        let ranges: Vec<_> = ranges.collect();
        let id = self.next_read;
        self.next_read += 1;
        let (mut bytes, mut skips) = (0, [0u32; 3]);
        for (part, range) in ranges.iter().enumerate() {
            let span = self.reader.span(range.file, range.offset, range.len)?;
            skips[part] = span.skip as u32;
            // SAFETY: the caller's contract.
            let buffer = unsafe { Buffer::from_raw(parts[part], span.len) };
            let read = Read {
                key: part_key(id, part),
                file: range.file,
                offset: range.offset,
                len: range.len,
                class,
                buffer,
            };
            self.reader.submit(read).map_err(|rejected| StoreError::Io(rejected.error))?;
            bytes += span.len as u64;
        }
        Ok(Some((id, bytes, skips)))
    }

    /// Starts the read of an expert from the file into its RAM slot.
    fn read(&mut self, layer: usize, swap: Swap, demand: bool) -> Result<(), StoreError> {
        let class = if demand { Class::Demand } else { Class::Prefetch };
        let parts: Vec<*mut u8> =
            (0..3).map(|part| self.ram_part(layer, swap.slot, part)).collect();
        // SAFETY: the buffers are this slot's parts of the region, which
        // nobody else touches while the slot is loading: no upload reads a
        // slot that is not held, and a held slot is never given to a read.
        let Some((id, bytes, skips)) =
            (unsafe { self.submit_expert_read(layer, swap.load, class, &parts)? })
        else {
            self.ram.sets[layer].abort(&swap);
            return Err(StoreError::Plan(format!("layer {layer} has no expert {}", swap.load)));
        };
        let (pool, slot) = (self.ram.pool_of[layer], self.ram.slot(layer, swap.slot));
        self.ram_skip[pool][slot as usize] = skips;
        if demand {
            self.stats.demand_reads += 1;
            self.stats.demand_read_bytes += bytes;
            self.ahead.demand_bytes += bytes;
        } else {
            self.stats.guess_reads += 1;
            self.stats.guess_read_bytes += bytes;
        }
        let ahead = !demand && self.ahead_started(layer, swap.load, id, bytes);
        self.reads.insert(
            id,
            ReadOp {
                layer,
                expert: swap.load,
                swap,
                parts_left: 3,
                failed: false,
                demand,
                ahead,
                since: Instant::now(),
            },
        );
        Ok(())
    }

    /// Starts a read of `expert` of `layer` into the RAM tier that a step
    /// waits for, if the tier has a slot for it.
    fn read_demanded(&mut self, layer: usize, expert: u32) -> Result<(), StoreError> {
        self.refresh_worth(layer);
        let started = self.ram.sets[layer].start_read(
            expert,
            Want::Demand,
            self.step,
            self.ram_worth.layer(layer),
        );
        if let Start::Slot(swap) = started {
            self.read(layer, swap, true)?;
        }
        Ok(())
    }

    /// A guess that is being read turned out to be needed: its read goes
    /// ahead of the other guesses.
    fn hurry(&mut self, layer: usize, expert: u32) {
        let found = self
            .reads
            .iter_mut()
            .find(|(_, op)| op.layer == layer && op.expert == expert && !op.demand);
        if let Some((id, op)) = found {
            op.demand = true;
            let id = *id;
            self.promote_read(id);
        }
    }

    /// Read `read` goes ahead of the guesses at the reader; a part that has
    /// finished meanwhile is fine as it is.
    fn promote_read(&self, read: u64) {
        for part in 0..3 {
            let _ = self.reader.promote(part_key(read, part));
        }
    }

    /// Read `read` is cancelled: what is at the drive comes back, the rest is
    /// not started.
    fn cancel_read(&self, read: u64) {
        for part in 0..3 {
            let _ = self.reader.cancel(part_key(read, part));
        }
    }

    /// Starts the upload of an expert that a step waits for and that is in
    /// RAM into a VRAM slot, if a slot can be had now, with its table entry
    /// behind it.
    fn promote(&mut self, layer: usize, expert: u32, loan: bool) -> Result<(), StoreError> {
        let started = self.upload(layer, expert, Want::Demand, true)?;
        if started && loan {
            self.vram.sets[layer].lend(expert);
            self.stats.loans += 1;
        }
        Ok(())
    }

    /// `expert` of `layer` has left VRAM slot `slot` (of the layer's pool):
    /// its table entry goes, and it comes down to RAM ([`ExpertStore::demote`]).
    fn evict_vram(&mut self, layer: usize, expert: u32, slot: u32) -> Result<(), StoreError> {
        self.stats.evictions += 1;
        self.devices[self.layers[layer].device].set_entry(layer, expert, -1)?;
        self.demote(layer, expert, slot)
    }

    /// Copies an expert that VRAM evicts from its slot (`slot` of the
    /// layer's pool) down to RAM, unless it is there or was never used.
    fn demote(&mut self, layer: usize, expert: u32, slot: u32) -> Result<(), StoreError> {
        let ram = &self.ram.sets[layer];
        if ram.contains(expert)
            || ram.is_loading(expert)
            || self.heat.layer(layer)[expert as usize] <= 0.0
            || !self.wait_for_stages(layer)?
        {
            return Ok(());
        }
        self.refresh_worth(layer);
        // It comes as an expert that was used, not as a guess: its worth is
        // its heat.
        let Start::Slot(swap) = self.ram.sets[layer].start_read(
            expert,
            Want::Demand,
            self.step,
            self.ram_worth.layer(layer),
        ) else {
            return Ok(());
        };
        let Some(ranges) = self.map.ranges(layer, expert as usize) else { return Ok(()) };
        let ranges: Vec<_> = ranges.collect();
        let g = self.layers[layer];
        let (pool, ram_slot) = (self.ram.pool_of[layer], self.ram.slot(layer, swap.slot));
        for (part, range) in ranges.iter().enumerate() {
            // The bytes go where a read of the expert would put them.
            let span = self.reader.span(range.file, range.offset, range.len)?;
            self.ram_skip[pool][ram_slot as usize][part] = span.skip as u32;
        }
        self.fetch(layer, swap, slot)?;
        self.stats.demote_bytes += g.expert_bytes();
        let mark = self.devices[g.device].mark(true)?;
        self.device_ops[g.device][1].push_back((mark, DeviceOp::Demote { layer, swap }));
        self.stats.demotions += 1;
        Ok(())
    }

    /// Takes the copies down that `device` has done: their experts are in their RAM slots.
    fn settle_down(&mut self, device: usize) -> Result<(), StoreError> {
        while let Some((mark, op)) = self.device_ops[device][1].front().copied() {
            if !self.devices[device].passed(mark)? {
                break;
            }
            self.device_ops[device][1].pop_front();
            if let DeviceOp::Demote { layer, swap } = op {
                self.fetched(layer, swap)?;
                self.ram.sets[layer].commit(&swap);
            }
        }
        Ok(())
    }

    /// Frees slots of `layer` until [`StoreConfig::vram_reserve`] are free,
    /// the coldest members first, and lists what was evicted (layer, expert,
    /// slot of the pool) for the copies down. Between steps only.
    fn refill_reserve(
        &mut self,
        layer: usize,
        evicted: &mut Vec<(usize, u32, u32)>,
    ) -> Result<(), StoreError> {
        let reserve = self.config.vram_reserve;
        if self.vram.sets[layer].n_free() >= reserve || self.layers[layer].drafter {
            return Ok(());
        }
        let given = self.vram.sets[layer].give_back(reserve, self.step, self.heat.layer(layer));
        let device = self.layers[layer].device;
        for slot in &given {
            if let Some(expert) = slot.evicted {
                self.stats.evictions += 1;
                self.devices[device].set_entry(layer, expert, -1)?;
                evicted.push((layer, expert, self.vram.slot(layer, slot.slot)));
            }
        }
        // The freed slots are taken again as they lie: a plain take hands out the lowest
        // numbers given back, and one of them may be a number whose slot went to another
        // layer (`rebalance`), with no memory behind it (an upload into it went to slot
        // `u32::MAX` of the pool).
        let slots: Vec<u32> = given.iter().map(|slot| self.vram.slot(layer, slot.slot)).collect();
        self.vram.retake(layer, &slots);
        self.worth_stale[layer] = true;
        Ok(())
    }
}
