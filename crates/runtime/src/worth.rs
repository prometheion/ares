//! What a byte of each place is worth: one placement by value per byte (#211).
//!
//! Every byte of VRAM and RAM holds what spares a step most per byte, layer by layer:
//!
//! - **an expert** in a place spares a step its expected picks per step times what one pick
//!   costs from the tier below ([`ExpertPrices`]: from RAM the cheapest of an upload, a read in
//!   place and the CPU's job; from the drive a read besides);
//! - **a page of K and V** in VRAM spares the cells a decode row reads of it, on every
//!   attention layer of the device, times what a cell costs from RAM more than from VRAM
//!   ([`KvPages`]);
//! - **a conversation of the prompt cache** spares what its next turn would read again, times how
//!   likely that turn is (`cache/weigh.rs`, which weighs it against the experts in RAM).
//!
//! Each of these is a list of units whose gains do not grow ([`Ask`]): the hottest expert of a
//! layer first, the first pages of K and V first (the newest cells of a short sequence are read
//! whole, those of a long one in part). So
//! dividing a place unit by unit to the ask whose next unit spares most per byte ([`fill`])
//! gives the most a place can spare, up to the last unit. Required data keeps its floor
//! (`Ask::floor`), whatever it is worth.
//!
//! The near pages of K and V are one number for every device of a pool (the page tables are
//! shared by all layers and devices): [`near_pages`] chooses it where the pages' gain over all
//! devices stops beating what their VRAM would spare as expert slots there ([`Curve`]: the
//! best a device's slots spare with so many bytes). With no heat known (a first load) every
//! expert of a layer counts as picked as often as any, and the rule is the one the load had
//! before #211 (#195): the average pick of a layer against the page.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// What one pick of an expert costs a decode step by where the expert lies when it is picked,
/// counted from a slot in VRAM (which costs nothing more: the step reads it with its other
/// weights).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertPrices {
    /// Seconds a pick costs from the tier in RAM: the cheapest way the device serves it (an
    /// upload, a read in place, the CPU's job), as measured.
    pub ram: f64,
    /// Seconds a pick costs that no tier holds: a read from the drive and then as from RAM.
    /// `None` where the drive was not measured (every expert the tiers want fits in RAM).
    pub drive: Option<f64>,
}

impl ExpertPrices {
    /// What the drive costs more than RAM, 0 where it was not measured.
    fn drive_more(&self) -> f64 {
        self.drive.map_or(0.0, |drive| (drive - self.ram).max(0.0))
    }
}

/// The expected picks of each expert of a layer in a decode step of one row, hottest first:
/// the layer routes `used` experts a row, shared by the heat; evenly where the heat says
/// nothing (a first load).
pub fn picks_per_step(heat: &[f32], used: u32) -> Vec<f64> {
    let mut picks = picks_of(heat, used);
    picks.sort_by(|a, b| b.total_cmp(a));
    picks
}

/// The expected picks of each expert of a layer in a decode step of one row, by expert
/// ([`picks_per_step`] before it sorts them): for a device that owns some of them.
pub fn picks_of(heat: &[f32], used: u32) -> Vec<f64> {
    let used = f64::from(used);
    let total: f64 = heat.iter().map(|h| f64::from(h.max(0.0))).sum();
    if total > 0.0 {
        heat.iter().map(|h| f64::from(h.max(0.0)) / total * used).collect()
    } else {
        vec![used / heat.len().max(1) as f64; heat.len()]
    }
}

/// What the slots of a layer in VRAM spare a step, slot by slot, for the layer's `picks`
/// (hottest first, [`picks_per_step`]): the `n`th slot holds the `n`th hottest expert, whose
/// pick would cost `prices.ram` without it. Where the tier in RAM holds only `held` of what is
/// left of the layer (below 1 on a machine short of RAM), the expert the slot sends to RAM
/// pushes the coldest of RAM's out to the drive: the `n`th slot spares that too, the pick of the
/// expert at rank `n + held x (experts - n)` times what the drive costs more.
pub fn vram_gains(picks: &[f64], prices: ExpertPrices, held: f64) -> Vec<f64> {
    let held = held.clamp(0.0, 1.0);
    let drive = prices.drive_more();
    let n = picks.len();
    (0..n)
        .map(|i| {
            let pushed = if held < 1.0 && drive > 0.0 {
                let at = i + (held * (n - i) as f64).floor() as usize;
                picks.get(at).copied().unwrap_or(0.0) * drive
            } else {
                0.0
            };
            picks[i] * prices.ram + pushed
        })
        .collect()
}

/// What the slots of a layer in RAM spare a step, slot by slot, where VRAM holds its `skip`
/// hottest experts: the `k`th slot holds the expert at rank `skip + k`, whose pick would come
/// from the drive without it. Where the drive was not measured the picks alone (the RAM's
/// layers compare among themselves at one price).
pub fn ram_gains(picks: &[f64], skip: usize, prices: ExpertPrices) -> Vec<f64> {
    let price = match prices.drive_more() {
        more if more > 0.0 => more,
        _ => 1.0,
    };
    picks.iter().skip(skip).map(|p| p * price).collect()
}

/// The K and V of the attention layers of one device, for what a page of it in VRAM spares a
/// decode row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvPages {
    /// Cells of a page.
    pub page_cells: u32,
    /// The most cells a decode row reads of a layer (the indexer's dense limit): a row of a
    /// sequence within it reads every cell, beyond it this many of all.
    pub read_cells: u32,
    /// Seconds a decode row's attention takes more for a cell of one layer read from
    /// page-locked RAM than from VRAM (measured at load).
    pub far_cell: f64,
    /// The device's attention layers.
    pub layers: u32,
}

impl KvPages {
    /// What page `page` of the pool (from 0) spares a decode step in VRAM: the cells a row reads
    /// of it, where the sequence that holds it is as long as the page makes it (its reads only
    /// thin out beyond), on every layer, at `far_cell`. The pool hands out its lowest pages
    /// first, so page `page` is reached by sequences of at least `page + 1` pages, and a row
    /// reads `read_cells` of all of them.
    pub fn gain(&self, page: u32) -> f64 {
        let cells = f64::from(self.page_cells);
        let length = f64::from(page.saturating_add(1)) * cells;
        let read = (f64::from(self.read_cells) / length).min(1.0);
        cells * read * self.far_cell * f64::from(self.layers)
    }
}

/// One user of a place: units of `unit` bytes, of which it keeps `floor` whatever they are
/// worth (required data), each next one sparing `gains[n]` seconds a step, not growing.
#[derive(Clone, Debug, PartialEq)]
pub struct Ask {
    pub unit: u64,
    pub floor: usize,
    pub gains: Vec<f64>,
}

impl Ask {
    /// What its `n`th unit spares per byte.
    fn per_byte(&self, n: usize) -> Option<f64> {
        self.gains.get(n).map(|g| g / self.unit.max(1) as f64)
    }
}

/// A unit offered by an ask in the heap of [`fill`] and [`Curve::of`]: the larger value per
/// byte first, at a tie the lower ask (layers in order) and then the earlier unit.
#[derive(Clone, Copy, Debug)]
struct Offer {
    per_byte: f64,
    ask: usize,
    unit: usize,
}

impl PartialEq for Offer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Offer {}
impl PartialOrd for Offer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Offer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.per_byte
            .total_cmp(&other.per_byte)
            .then(other.ask.cmp(&self.ask))
            .then(other.unit.cmp(&self.unit))
    }
}

/// Divides `room` bytes of a place among `asks` by value per byte: each its floor first (as
/// many of its units as it has gains for, at least), then unit by unit to the ask whose next
/// unit spares most per byte, as long as one fits. Units that spare nothing are not given.
/// Returns the units of each ask, or `None` when the floors do not fit.
pub fn fill(room: u64, asks: &[Ask]) -> Option<Vec<usize>> {
    let mut given: Vec<usize> = asks.iter().map(|a| a.floor).collect();
    let floors: u64 = asks.iter().map(|a| a.unit * a.floor as u64).sum();
    let mut left = room.checked_sub(floors)?;
    let mut heap: BinaryHeap<Offer> = asks
        .iter()
        .enumerate()
        .filter_map(|(ask, a)| {
            a.per_byte(a.floor).map(|per_byte| Offer { per_byte, ask, unit: a.floor })
        })
        .collect();
    while let Some(offer) = heap.pop() {
        if offer.per_byte <= 0.0 {
            break;
        }
        let a = &asks[offer.ask];
        if a.unit > left {
            // It does not fit; a smaller unit of another ask may.
            continue;
        }
        left -= a.unit;
        given[offer.ask] += 1;
        if let Some(per_byte) = a.per_byte(offer.unit + 1) {
            heap.push(Offer { per_byte, ask: offer.ask, unit: offer.unit + 1 });
        }
    }
    Some(given)
}

/// What the best `bytes` of a place's asks spare a step, for any `bytes`: their units in the
/// order [`fill`] gives them, the floors first (they are held whatever), summed. Past the
/// floors it does not grow faster as bytes are added, so the loss of `n` bytes taken from it
/// grows with `n`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve {
    /// The bytes and the gain summed up to and with each unit.
    steps: Vec<(u64, f64)>,
}

impl Curve {
    /// The curve of `asks`.
    pub fn of(asks: &[Ask]) -> Self {
        let floor = |a: &Ask| a.floor.min(a.gains.len());
        let mut heap: BinaryHeap<Offer> = asks
            .iter()
            .enumerate()
            .filter_map(|(ask, a)| {
                a.per_byte(floor(a)).map(|per_byte| Offer { per_byte, ask, unit: floor(a) })
            })
            .collect();
        let bytes: u64 = asks.iter().map(|a| a.unit * floor(a) as u64).sum();
        let gain: f64 = asks.iter().map(|a| a.gains[..floor(a)].iter().sum::<f64>()).sum();
        let mut steps = if bytes > 0 { vec![(bytes, gain)] } else { Vec::new() };
        let (mut bytes, mut gain) = (bytes, gain);
        while let Some(offer) = heap.pop() {
            if offer.per_byte <= 0.0 {
                break;
            }
            let a = &asks[offer.ask];
            bytes += a.unit;
            gain += a.gains[offer.unit];
            steps.push((bytes, gain));
            if let Some(per_byte) = a.per_byte(offer.unit + 1) {
                heap.push(Offer { per_byte, ask: offer.ask, unit: offer.unit + 1 });
            }
        }
        Self { steps }
    }

    /// What the best `bytes` spare a step, a unit cut short counted by the part of it that
    /// fits.
    pub fn at(&self, bytes: u64) -> f64 {
        let i = self.steps.partition_point(|(b, _)| *b <= bytes);
        let (b0, g0) = if i == 0 { (0, 0.0) } else { self.steps[i - 1] };
        match self.steps.get(i) {
            Some((b1, g1)) if *b1 > b0 => g0 + (g1 - g0) * (bytes - b0) as f64 / (b1 - b0) as f64,
            _ => g0,
        }
    }

    /// The bytes after which nothing more is spared: every unit worth something is in.
    pub fn bytes(&self) -> u64 {
        self.steps.last().map_or(0, |(b, _)| *b)
    }

    /// What the last unit within `bytes` spares per byte (0 where none is).
    pub fn per_byte_at(&self, bytes: u64) -> f64 {
        let i = self.steps.partition_point(|(b, _)| *b <= bytes);
        match i {
            0 => self.steps.first().map_or(0.0, |(b, g)| g / *b.max(&1) as f64),
            i => {
                let (b1, g1) = self.steps[i - 1];
                let (b0, g0) = if i >= 2 { self.steps[i - 2] } else { (0, 0.0) };
                (g1 - g0) / (b1 - b0).max(1) as f64
            }
        }
    }
}

/// One device's part of the choice of near pages ([`near_pages`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NearDevice {
    /// What a page of K and V in VRAM spares there.
    pub kv: KvPages,
    /// The bytes of VRAM a page's K and V take there.
    pub page_bytes: u64,
    /// The bytes the expert slots have there beside page 0 and the indexer's keys, which the
    /// near pages beyond page 0 take from.
    pub room: u64,
    /// What the slots spare with so many bytes.
    pub slots: Curve,
}

impl NearDevice {
    /// What its slots lose a step when the `page`th page (from 1) takes its VRAM: without end
    /// where the page does not fit in the room at all.
    fn loss(&self, page: u32) -> f64 {
        if self.page_bytes.saturating_mul(u64::from(page)) > self.room {
            return f64::INFINITY;
        }
        let before = self.room.saturating_sub(self.page_bytes * u64::from(page - 1));
        let after = self.room.saturating_sub(self.page_bytes * u64::from(page));
        self.slots.at(before) - self.slots.at(after)
    }
}

/// The near pages chosen, and what the last of them weighed ([`near_pages`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NearChoice {
    /// Pages from the first whose K and V stay in VRAM, at least page 0.
    pub pages: u32,
    /// What the next page would spare a step in VRAM, and what its VRAM spares as slots, over
    /// all devices (seconds): the page did not pay because the first is not above the second.
    /// Both 0 where `most` stopped it.
    pub next_gain: f64,
    pub next_loss: f64,
}

/// How many of the first pages of K and V stay in VRAM: page 0 always, and each next page while
/// what it spares a step over all `devices` ([`KvPages::gain`]) beats what its VRAM spares as
/// slots there ([`Curve`]), at most `most`. A device whose slots already hold everything worth
/// something loses nothing to a page until its room runs out, and a page that costs the slots
/// nothing stays near whatever it spares (the free pages of the rule before #211: a link whose
/// measured extra cost of a cell came out as 0 does not send them to RAM). The gain of the
/// pages falls and the loss of the slots grows with the page, so the pages that pay are the
/// first ones.
pub fn near_pages(devices: &[NearDevice], most: u32) -> NearChoice {
    let gain = |page: u32| devices.iter().map(|d| d.kv.gain(page)).sum::<f64>();
    let loss = |page: u32| devices.iter().map(|d| d.loss(page)).sum::<f64>();
    let pays = |pages: u32| {
        pages <= 1 || {
            let loss = loss(pages - 1);
            loss <= 0.0 || gain(pages - 1) > loss
        }
    };
    let most = most.max(1);
    let (mut lo, mut hi) = (1, most);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if pays(mid) { lo = mid } else { hi = mid - 1 }
    }
    let (next_gain, next_loss) = if lo < most { (gain(lo), loss(lo)) } else { (0.0, 0.0) };
    NearChoice { pages: lo, next_gain, next_loss }
}

/// The share of the far blocks a decode row reads that copies holding twice a row's picks had
/// from the steps before (#318). Measured with the 35B on the RTX 4070, 1 024 copies a layer:
/// 77 to 79 % of a row's picks at 124 000 tokens, 62 to 64 % at 384 000 (the picks move more
/// between steps in a longer context); the longer contexts are where the copies are weighed, so
/// the lower value. See `docs/dev/experiments/qwen4-35b.md` ("Copies of the far blocks in VRAM").
pub const FAR_KEPT: f64 = 0.62;

/// The copies in VRAM of the far blocks a decode step reads (#318, `ares_cuda::FarBlocks`): each
/// attention layer keeps a number of blocks of the far pages that its indexer picked, from step
/// to step. Consecutive steps pick mostly the same blocks, so copies that hold a row's far picks
/// spare the next step the share of them it picks again ([`FarCopies::kept`]) at the price of a
/// far cell; and a near page then spares only what the copies do not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarCopies {
    /// What a far cell costs a decode row on the device, and its attention layers.
    pub kv: KvPages,
    /// The cells of one of the indexer's picks, and those of one copy, which a miss brings whole.
    /// An indexer that picks single cells has copies of more than it reads.
    pub pick_cells: u32,
    pub copy_cells: u32,
    /// What bringing one cell of a layer over the link takes (seconds), for the cells of a copy
    /// that no row asked for.
    pub link_cell: f64,
    /// VRAM a slot takes over the device's attention layers.
    pub slot_bytes: u64,
    /// The share of the far blocks a row reads that the copies hold from the steps before
    /// ([`FAR_KEPT`]).
    pub kept: f64,
    /// The sequences a step serves at once (`--parallel`), whose rows read blocks of their own.
    pub sequences: u32,
}

impl FarCopies {
    /// The slots a layer keeps: twice the picks a decode row reads of it beyond the dense
    /// limit for every sequence a step serves, so that the picks of a step and those of the
    /// step before fit, as a power of two, and at least `least`. Picks smaller than a copy may
    /// each lie in one of their own.
    pub fn slots(&self, least: u32) -> u32 {
        let row = (self.kv.read_cells / self.pick_cells.max(1)).max(1);
        (2 * row * self.sequences.max(1)).next_power_of_two().max(least)
    }

    /// What the copies spare a decode row of a sequence of `cells` cells whose first
    /// `near_cells` lie in VRAM: the share of its reads beyond them (spread over the sequence
    /// as [`KvPages::gain`] counts them), `kept` of those, at the price of a far cell on every
    /// layer, less what the misses bring beside the cells they are for. Nothing within the dense
    /// limit, where a row reads its cells without picks.
    pub fn gain(&self, cells: u32, near_cells: u32) -> f64 {
        if cells <= self.kv.read_cells || cells <= near_cells {
            return 0.0;
        }
        let far = f64::from(cells - near_cells) / f64::from(cells);
        let reads = f64::from(self.kv.read_cells) * far;
        (self.kept * reads * self.kv.far_cell - reads * self.missed()) * f64::from(self.kv.layers)
    }

    /// What the cells a miss brings beside the picked ones cost, over all the cells a row reads:
    /// 0 where a pick is as large as a copy.
    fn missed(&self) -> f64 {
        let beside = f64::from(self.copy_cells) / f64::from(self.pick_cells.max(1)) - 1.0;
        (1.0 - self.kept).max(0.0) * beside.max(0.0) * self.link_cell
    }

    /// What a near page spares where the copies serve the far reads: only the reads they miss.
    pub fn near_pages(&self) -> KvPages {
        let far_cell = self.kv.far_cell * (1.0 - self.kept).max(0.0) + self.missed();
        KvPages { far_cell, ..self.kv }
    }
}

/// One device's part of the choice of copies of far blocks ([`far_copies`]).
#[derive(Clone, Debug, PartialEq)]
pub struct FarDevice {
    /// What the copies spare there.
    pub copies: FarCopies,
    /// The bytes they take whatever their number (the map of the far pages' blocks).
    pub fixed: u64,
    /// The bytes the expert slots have there, which the copies take from.
    pub room: u64,
    /// What the slots spare with so many bytes.
    pub slots: Curve,
}

impl FarDevice {
    /// The bytes `slots` copies a layer take there.
    pub fn bytes(&self, slots: u32) -> u64 {
        self.fixed + self.copies.slot_bytes * u64::from(slots)
    }
}

/// The copies of far blocks chosen, and what they weighed ([`far_copies`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FarChoice {
    /// Slots a layer keeps, 0 for none.
    pub slots: u32,
    /// The slots weighed (also where they did not pay).
    pub weighed: u32,
    /// What they spare a decode row over all devices, and what their VRAM spares as expert
    /// slots there (seconds).
    pub gain: f64,
    pub loss: f64,
}

/// Whether the attention layers keep copies of the far blocks they read, and how many: as many
/// as [`FarCopies::slots`] says on every device (the same count everywhere: the pool's tables
/// are shared) where what they spare a decode row of a sequence of `cells` cells with
/// `near_cells` of them near beats what their VRAM spares as expert slots; none otherwise, and
/// none where a device's room does not hold them.
pub fn far_copies(devices: &[FarDevice], (cells, near_cells): (u32, u32), least: u32) -> FarChoice {
    let slots = devices.iter().map(|d| d.copies.slots(least)).max().unwrap_or(0);
    let gain: f64 = devices.iter().map(|d| d.copies.gain(cells, near_cells)).sum();
    let mut loss = 0.0;
    for d in devices {
        let bytes = d.bytes(slots);
        if bytes > d.room {
            loss = f64::INFINITY;
            break;
        }
        loss += d.slots.at(d.room) - d.slots.at(d.room - bytes);
    }
    let pays = slots > 0 && gain > loss;
    FarChoice { slots: if pays { slots } else { 0 }, weighed: slots, gain, loss }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM: ExpertPrices = ExpertPrices { ram: 100e-6, drive: None };

    fn kv(far_cell: f64) -> KvPages {
        KvPages { page_cells: 128, read_cells: 2048, far_cell, layers: 10 }
    }

    #[test]
    fn picks_follow_the_heat_hottest_first_and_are_even_without_it() {
        assert_eq!(picks_per_step(&[1.0, 3.0, 0.0, 4.0], 2), [1.0, 0.75, 0.25, 0.0]);
        assert_eq!(picks_per_step(&[0.0; 4], 2), [0.5; 4]);
    }

    #[test]
    fn a_vram_slot_spares_its_pick_from_ram_and_on_a_short_machine_the_drive_read_it_pushes_out() {
        let picks = [0.4, 0.3, 0.2, 0.1];
        assert_eq!(vram_gains(&picks, RAM, 1.0), picks.map(|p| p * 100e-6));
        // Half of what is left fits in RAM: the slot of rank 0 pushes rank 2 to the drive.
        let short = ExpertPrices { ram: 100e-6, drive: Some(1100e-6) };
        let gains = vram_gains(&picks, short, 0.5);
        assert!((gains[0] - (0.4 * 100e-6 + 0.2 * 1000e-6)).abs() < 1e-12);
        assert!(gains.windows(2).all(|w| w[0] >= w[1]), "the gains do not grow: {gains:?}");
        // RAM's slots begin where VRAM's end, priced at the drive.
        let ram = ram_gains(&picks, 2, short);
        assert!((ram[0] - 0.2 * 1000e-6).abs() < 1e-12 && ram.len() == 2);
    }

    #[test]
    fn copies_of_far_blocks_hold_two_rows_of_picks_and_spare_what_the_next_step_reads_again() {
        let copies = FarCopies {
            kv: kv(100e-9),
            pick_cells: 4,
            copy_cells: 4,
            link_cell: 50e-9,
            slot_bytes: 43_520,
            kept: 0.9,
            sequences: 1,
        };
        assert_eq!(copies.slots(1024), 1024, "2 x 512 blocks");
        assert_eq!(copies.slots(4096), 4096);
        assert_eq!(FarCopies { sequences: 3, ..copies }.slots(1024), 4096, "3 x 2 x 512 blocks");
        // Nothing within the dense limit or the near pages; beyond, the far share of the reads.
        assert_eq!(copies.gain(2048, 0), 0.0);
        assert_eq!(copies.gain(100_000, 100_000), 0.0);
        let half = copies.gain(200_000, 100_000);
        assert!((half - 0.9 * 1024.0 * 100e-9 * 10.0).abs() < 1e-12, "{half}");
        assert!(copies.gain(400_000, 100_000) > half);
        // A near page spares only the reads the copies miss.
        assert!((copies.near_pages().far_cell - 10e-9).abs() < 1e-18);
    }

    /// Picks of single cells: a slot for each of a row's 2048, and a miss brings four cells for the
    /// one it is for.
    #[test]
    fn copies_of_single_picked_cells_bring_more_than_a_row_reads() {
        let blocks = FarCopies {
            kv: kv(100e-9),
            pick_cells: 4,
            copy_cells: 4,
            link_cell: 50e-9,
            slot_bytes: 43_520,
            kept: 0.9,
            sequences: 1,
        };
        let cells = FarCopies { pick_cells: 1, ..blocks };
        assert_eq!((blocks.slots(1024), cells.slots(1024)), (1024, 4096));
        // Half of 2048 reads lie far, a tenth of them miss, and three cells come beside each.
        let less = blocks.gain(200_000, 100_000) - cells.gain(200_000, 100_000);
        assert!((less - 1024.0 * 0.1 * 3.0 * 50e-9 * 10.0).abs() < 1e-12, "{less}");
        let spared = cells.near_pages().far_cell - blocks.near_pages().far_cell;
        assert!((spared - 0.1 * 3.0 * 50e-9).abs() < 1e-18);
    }

    #[test]
    fn copies_of_far_blocks_are_kept_where_they_spare_more_than_their_vram_as_slots() {
        let copies = FarCopies {
            kv: kv(100e-9),
            pick_cells: 4,
            copy_cells: 4,
            link_cell: 50e-9,
            slot_bytes: 43_520,
            kept: 0.9,
            sequences: 1,
        };
        let bytes = 43_520 * 1024;
        // Slots that spare 1 us per MiB in a room they fill: 42.5 us for the copies' 42.5 MiB.
        let slots = Curve::of(&[Ask { unit: 1 << 20, floor: 0, gains: vec![1e-6; 1000] }]);
        let full = 1000 << 20;
        let device = |room| FarDevice { copies, fixed: 0, room, slots: slots.clone() };
        let deep = far_copies(&[device(full)], (400_000, 100_000), 1024);
        assert_eq!((deep.slots, deep.weighed), (1024, 1024));
        let loss = bytes as f64 / f64::from(1 << 20) * 1e-6;
        assert!(deep.gain > deep.loss && (deep.loss - loss).abs() < 1e-9, "{deep:?}");
        // Where the room holds more than the slots want, the copies cost them less.
        assert!(far_copies(&[device(full + bytes / 2)], (400_000, 100_000), 1024).loss < loss);
        // A context within the near pages gains nothing: no copies.
        let short = far_copies(&[device(full)], (100_000, 100_000), 1024);
        assert_eq!((short.slots, short.weighed), (0, 1024));
        // A room that does not hold them: none.
        let tight = far_copies(&[device(bytes - 1)], (400_000, 100_000), 1024);
        assert_eq!(tight.slots, 0);
        assert!(tight.loss.is_infinite());
        // Two devices: the gains and losses of both.
        let two = far_copies(&[device(full), device(full)], (400_000, 100_000), 1024);
        assert!((two.gain - 2.0 * deep.gain).abs() < 1e-12 && two.slots == 1024);
    }

    #[test]
    fn a_page_of_k_and_v_spares_all_its_cells_within_the_dense_limit_and_a_share_beyond() {
        let kv = kv(1e-9);
        let whole = 128.0 * 1e-9 * 10.0;
        assert!((kv.gain(0) - whole).abs() < 1e-15);
        assert!((kv.gain(15) - whole).abs() < 1e-15, "16 pages are 2048 cells");
        assert!((kv.gain(31) - whole / 2.0).abs() < 1e-15, "32 pages: half of each is read");
    }

    #[test]
    fn a_place_goes_unit_by_unit_to_what_spares_most_per_byte_floors_first() {
        let peaked = Ask { unit: 10, floor: 1, gains: vec![9.0, 1.0, 0.5, 0.1] };
        let flat = Ask { unit: 10, floor: 0, gains: vec![2.0; 4] };
        let cache = Ask { unit: 5, floor: 0, gains: vec![0.6; 8] };
        assert_eq!(fill(60, &[peaked.clone(), flat.clone(), cache.clone()]), Some(vec![1, 4, 2]));
        // The floor is kept even where it is worth less than what it displaces.
        let poor = Ask { unit: 10, floor: 2, gains: vec![0.0; 4] };
        assert_eq!(fill(30, &[poor.clone(), flat.clone()]), Some(vec![2, 1]));
        assert_eq!(fill(10, &[poor, flat]), None, "floors that do not fit");
        // A unit that does not fit leaves the room to smaller ones.
        assert_eq!(
            fill(15, &[Ask { unit: 20, floor: 0, gains: vec![9.0] }, cache]),
            Some(vec![0, 3])
        );
    }

    #[test]
    fn the_curve_is_what_fill_spares_and_its_slope_falls() {
        let asks = [
            Ask { unit: 10, floor: 0, gains: vec![9.0, 1.0] },
            Ask { unit: 10, floor: 0, gains: vec![2.0, 2.0] },
        ];
        let curve = Curve::of(&asks);
        assert_eq!(curve.at(0), 0.0);
        assert_eq!(curve.at(10), 9.0);
        assert_eq!(curve.at(15), 10.0);
        assert_eq!(curve.at(40), 14.0);
        assert_eq!(curve.at(400), 14.0);
        assert_eq!(curve.bytes(), 40);
        assert!((curve.per_byte_at(40) - 0.1).abs() < 1e-12);
        assert!((curve.per_byte_at(25) - 0.2).abs() < 1e-12);
    }

    /// A floor is held whatever it spares, so the curve counts it first: the bytes past it are
    /// what a near page takes from (review of #211: the curve ranked a cold layer's floor
    /// slots below a hot layer's last, and priced a page's VRAM too low).
    #[test]
    fn the_curve_holds_the_floors_first() {
        let asks = [
            Ask { unit: 10, floor: 1, gains: vec![1.0, 0.5] },
            Ask { unit: 10, floor: 0, gains: vec![5.0, 4.0] },
        ];
        let curve = Curve::of(&asks);
        assert_eq!(curve.at(10), 1.0);
        assert_eq!(curve.at(20), 6.0);
        assert_eq!(curve.at(30), 10.0);
        assert_eq!(curve.at(40), 10.5);
        assert_eq!(curve.bytes(), 40);
    }

    /// One device of `layers` layers of `experts` experts with `heat` per layer, slots of `unit`
    /// bytes, room for `slots` of them.
    fn device(
        heat: &[Vec<f32>],
        unit: u64,
        slots: u64,
        page_bytes: u64,
        far_cell: f64,
    ) -> NearDevice {
        let asks: Vec<Ask> = heat
            .iter()
            .map(|h| Ask { unit, floor: 0, gains: vram_gains(&picks_per_step(h, 8), RAM, 1.0) })
            .collect();
        NearDevice { kv: kv(far_cell), page_bytes, room: unit * slots, slots: Curve::of(&asks) }
    }

    #[test]
    fn without_heat_the_near_pages_are_those_of_the_average_pick() {
        // The rule before #211: a page pays up to a context of read x cost / gain, where gain is
        // a page's bytes as slots at the average pick (8 of 128).
        let flat = vec![vec![0.0f32; 128]; 4];
        let d = device(&flat, 1 << 20, 400, 4 << 20, 1e-7);
        let cost: f64 = 128.0 * 1e-7 * 10.0;
        let gain = 4.0 * 8.0 / 128.0 * 100e-6;
        let pays_to = 2048.0 * cost / gain;
        let choice = near_pages(std::slice::from_ref(&d), 10_000);
        let expected = (pays_to / 128.0_f64).floor() as u32;
        assert!(expected > 50, "the case is one where pages pay: {expected}");
        assert!(choice.pages.abs_diff(expected) <= 1, "{} against {expected}", choice.pages);
        assert!(choice.next_gain <= choice.next_loss);
    }

    #[test]
    fn a_peaked_profile_frees_vram_for_pages_where_the_coldest_slot_spares_little() {
        // Each layer picks 8 of 128, nearly always among the same 16: its slots beyond 16 spare
        // almost nothing, so pages of K and V take that VRAM where flat heat kept it as slots.
        let peaked: Vec<Vec<f32>> =
            (0..4).map(|_| (0..128).map(|e| if e < 16 { 100.0 } else { 0.1 }).collect()).collect();
        let flat = vec![vec![0.0f32; 128]; 4];
        let unit = 1 << 20;
        let (hot, even) = (
            near_pages(&[device(&peaked, unit, 256, 4 << 20, 1e-9)], 10_000),
            near_pages(&[device(&flat, unit, 256, 4 << 20, 1e-9)], 10_000),
        );
        assert!(hot.pages > even.pages, "{} pages with heat, {} without", hot.pages, even.pages);
        // Room enough for every expert beside the pages: all pages up to `most` stay near.
        let all = near_pages(&[device(&peaked, unit, 4 * 128 + 400, 4 << 20, 1e-9)], 50);
        assert_eq!(all.pages, 50);
        // The pages never take more than the room.
        assert!(near_pages(&[device(&flat, unit, 40, 4 << 20, 1.0)], 1000).pages <= 11);
        // A device that measured no cost of RAM keeps page 0 alone where a page costs slots,
        // and the free pages where its room holds every expert beside them (review of #211:
        // they went to RAM).
        assert_eq!(near_pages(&[device(&flat, unit, 256, 4 << 20, 0.0)], 100).pages, 1);
        assert_eq!(near_pages(&[device(&flat, unit, 4 * 128 + 400, 4 << 20, 0.0)], 50).pages, 50);
        let roomy = near_pages(&[device(&flat, unit, 4 * 128 + 400, 4 << 20, 0.0)], 1000);
        assert_eq!(roomy.pages, 101, "the pages that fit beside every expert: {roomy:?}");
    }

    /// The 35B on one card (40 layers of 256 experts of 1.74 MB, 8 picked a row; 10 attention
    /// layers, 1.33 MiB of K and V a page; 41 ns a cell and layer from RAM, 75 us an upload):
    /// with no heat known some 450 pages pay, as with the rule before #211; on a machine whose
    /// RAM holds 30 % of what the tier wants a slot also spares the drive's reads, and the pages
    /// near are several times fewer; two cards that share the layers choose as one.
    #[test]
    fn the_35b_on_one_card_keeps_hundreds_of_pages_near_and_fewer_on_a_short_machine() {
        let (expert, page) = (1_740_000u64, 1_392_640u64);
        let flat = vec![0.0f32; 256];
        let card = |layers: u32, prices: ExpertPrices, held: f64| {
            let asks: Vec<Ask> = (0..layers * 4)
                .map(|_| Ask {
                    unit: expert,
                    floor: 0,
                    gains: vram_gains(&picks_per_step(&flat, 8), prices, held),
                })
                .collect();
            NearDevice {
                kv: KvPages { page_cells: 128, read_cells: 2051, far_cell: 41e-9, layers },
                page_bytes: page * u64::from(layers) / 10,
                room: (10u64 << 30) * u64::from(layers) / 10,
                slots: Curve::of(&asks),
            }
        };
        let ample = ExpertPrices { ram: 75e-6, drive: Some(75e-6 + (2 << 20) as f64 / 3e9) };
        let one = near_pages(&[card(10, ample, 1.0)], 10_000);
        assert!((440..=450).contains(&one.pages), "{one:?}");
        let both = near_pages(&[card(5, ample, 1.0), card(5, ample, 1.0)], 10_000);
        assert!(both.pages.abs_diff(one.pages) <= 1, "{both:?} {one:?}");
        let starved = near_pages(&[card(10, ample, 0.3)], 10_000);
        assert!(starved.pages * 4 < one.pages, "{starved:?} {one:?}");
        // A link that reads a cell nearly as fast as VRAM: page 0 alone.
        let mut fast = card(10, ample, 1.0);
        fast.kv.far_cell = 0.5e-9;
        assert_eq!(near_pages(&[fast], 10_000).pages, 1);
    }
}
