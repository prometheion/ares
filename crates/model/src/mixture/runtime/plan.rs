//! What the server asks of the model before it opens it: the rows of a step,
//! where the layers go and what a page takes on each device, the expert slots
//! each device cannot do without, and the widest step the expert slots can
//! lend for.

use ares_gguf::Gguf;
use ares_gpu::MAX_BATCH;
use ares_runtime::ModelError;
use ares_runtime::expert_store::{StoreConfig, cut_pools};

use super::super::feed::{Layout, read_block};
use super::super::options::ModelOptions;
use super::super::part::{Frame, Options, PartShape};
use super::super::placement::{
    Chosen, DeviceMemory, PartPlan, Placement, TensorChoice, choose, reads_fused, unshared,
};
use super::{OpenError, block_of};
use crate::architectures;
use crate::mixture::backend::prelude::*;
use crate::mixture::describe;
use crate::pipeline::handover::held_tap_bytes;
use crate::pipeline::{Shape, Tensors};

/// The rows of a step to open the model with on `devices`: as many as the scratch of a step
/// may take of the smaller device's memory (a thirty-second; the rest is slots for experts and
/// the pools of K and V), as a power of two between eight (the decode kernels' limit) and
/// 4096.
///
/// A step of more rows reads the experts of a layer once for more of them, and every byte of
/// the scratch is a byte less for expert slots, which the generating steps miss: measured on
/// Flash-Next, 2048 rows (1.4 GiB of scratch on a 12 GiB card) cost a third to a half of the
/// generation speed through the slots they took. The scratch grows with the rows, about 0.7 MiB
/// a row for Flash-Next; `opts` supplies the other choices of the part, whose `max_rows` is
/// ignored. A device under the operator's cap (`--vram`, [`ares_cuda::vram`]) counts as a
/// device of that size, as a card that small would size its step: under a cap of 4 GiB on a
/// 12 GiB card a step of 512 rows took 571 MiB of the 4 GiB.
pub fn step_rows<B: MixtureGpu>(
    gguf: &Gguf,
    devices: &[B::Device],
    opts: &Options,
) -> Result<u32, OpenError> {
    let total: Vec<(u64, u64)> = devices
        .iter()
        .map(|d| (B::memory_limit(d), ares_gpu::Device::max_buffer_bytes(d)))
        .collect();
    step_rows_for(&describe(gguf)?.1, &total, opts)
}

/// The memory a device of `total` bytes counts with for the rows of a step under `limit`: the
/// cap where the operator named one, otherwise all of it (a reserve for other programs is no
/// smaller card).
pub fn memory_of(total: u64, limit: Option<ares_cuda::vram::VramLimit>) -> u64 {
    match limit {
        Some(ares_cuda::vram::VramLimit::Cap(cap)) => total.min(cap),
        _ => total,
    }
}

/// [`step_rows`] on devices that are not open: `total` is the memory each has and the most bytes
/// of one buffer it makes. The step's scratch is one buffer, so it stays under the largest
/// (#322).
pub fn step_rows_for(
    config: &Shape,
    total: &[(u64, u64)],
    opts: &Options,
) -> Result<u32, OpenError> {
    let room = total.iter().map(|(bytes, largest)| (bytes / 32).min(*largest)).min().unwrap_or(0);
    let mut rows = WIDE_ROWS;
    while rows > MAX_BATCH {
        let opts = Options { max_rows: rows, ..opts.clone() };
        // The scratch of the part with everything: the widest a part is.
        let shape = PartShape::whole(config, 0..config.n_layer(), true);
        let frame = Frame::new(config, &opts, &shape, 1)?;
        if frame.step_bytes(&opts) <= room {
            break;
        }
        rows /= 2;
    }
    Ok(rows)
}

/// What a part's own memory grows by where its steps take up to `asked` rows on VRAM that the
/// slots lend, beside the `own` rows it is laid out for: the inputs, the exchange and the
/// predictions of the wider step, and the rows of the `taps` it holds for a DFlash drafter on
/// another device ([`batch_rows`] takes the same from the slots). For a plan made before the rows
/// are chosen: the most they add to a part that holds the whole model.
pub fn step_growth(
    config: &Shape,
    opts: &Options,
    own: u32,
    asked: u32,
    taps: usize,
) -> Result<u64, OpenError> {
    let shape = PartShape::whole(config, 0..config.n_layer(), true);
    let bytes = |opts: Options| -> Result<u64, OpenError> {
        Ok(Frame::new(config, &opts, &shape, 1)?.step_bytes(&opts))
    };
    let narrow = bytes(Options { max_rows: own, own_rows: 0, ..opts.clone() })?;
    let wide = bytes(Options { max_rows: asked.max(own), own_rows: own, ..opts.clone() })?;
    let held = held_tap_bytes(taps, asked.saturating_sub(own), config.n_embd as u32);
    Ok(wide.saturating_sub(narrow) + held)
}

/// Whether a model opened with `opts` on `devices` devices, with a DFlash drafter or
/// without (`dflash`), reads a prompt wider than the parts' own scratch layer by layer
/// ([`ModelOptions::pass_rows`]): its micro-batches take the many-row kernels, K and V
/// have no exact pool (whose tiles convert per step for every layer at once), no DFlash
/// drafter reads taps of a step's rows at some layers, and the placement is one the
/// pass is built for.
pub fn reads_layer_by_layer(opts: &Options, dflash: bool) -> bool {
    opts.own_rows() >= 2 * MAX_BATCH
        && crate::blocks::kv::draft_window_limit(opts.kv.0, opts.kv.1).is_none()
        && !dflash
}

/// The pass rows a model opened with `opts` and the DFlash drafter `dflash` actually uses:
/// `pass_rows` where it reads prompts layer by layer and the passes are wider than its own
/// rows, 0 otherwise. A model that takes steps on lent VRAM has a frame with the wide step's
/// far copy and predictions, which passes size away; clearing the option keeps its frames safe.
pub(crate) fn pass_rows_in_effect(pass_rows: u32, opts: &Options, dflash: bool) -> u32 {
    match pass_rows > opts.own_rows() && reads_layer_by_layer(opts, dflash) {
        true => pass_rows,
        false => 0,
    }
}

/// What the drafters take of the bytes for expert slots on the device with
/// the head, for the plan of the context: the tensors of the MTP block in
/// `mtp` but its experts (which are in the tiers of the expert store, a layer
/// of it), and the weights of the DFlash drafter `dflash`, each with a margin
/// of 128 MiB for its pools and buffers. The rows of the embedding table the
/// MTP block reads for the tokens it drafts lie in page-locked RAM, which the
/// model counts in what it needs to run (272.8 MiB for Qwen4-35B-A3B, 497 MiB
/// for Flash-Next, fewer with a draft vocabulary).
pub fn drafter_bytes(mtp: Option<&Gguf>, dflash: Option<&crate::dflash::File>) -> u64 {
    mtp.map_or(0, |file| architectures::block_bytes_but_experts(file) + DRAFTER_MARGIN)
        + dflash.map_or(0, |file| file.bytes() + DRAFTER_MARGIN)
}

/// What the plan adds to the weights of each drafter beside the head for its pools and buffers.
pub const DRAFTER_MARGIN: u64 = 128 << 20;

/// What a DFlash drafter of `dflash` on a device of its own (`--draft-device`) takes of the
/// bytes for expert slots on the device with the head, for the plan of the context: the rows
/// of its taps of a step that may run as recorded graphs, a piece of a wider step's tap
/// (`pipeline::dflash::Hooks::away`), and a margin of 32 MiB for the kernels and the
/// lanes to the drafter's device. 10.4 MiB and the margin for Flash-Next's drafter (five taps
/// of 2 560 values).
pub fn away_bytes(dflash: &crate::dflash::File) -> u64 {
    away_bytes_of(dflash.config.target_layers.len(), dflash.config.n_embd)
}

/// [`away_bytes`] of a drafter that reads `taps` layers of `n_embd` values, for a drafter whose
/// file is not there.
pub fn away_bytes_of(taps: usize, n_embd: usize) -> u64 {
    const MARGIN: u64 = 32 << 20;
    crate::pipeline::dflash::away_head_bytes(taps, n_embd, MAX_BATCH) + MARGIN
}

/// What the tier of experts in page-locked RAM can use and what it cannot do without, for the
/// plan of the context ([`tier_want`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierWant {
    /// The most it can use: what the store books as its want, never less than `floor`.
    pub want: u64,
    /// The least it keeps however short the RAM is: its staging slots and two slots of every
    /// layer, as the store has them where VRAM holds a step's picks of a layer
    /// (`Layout::ram_floor`); a little more where it does not (a small card), so this is the
    /// least of it.
    pub floor: u64,
}

/// The tier of experts of the model of `gguf` placed as `placement`, with the MTP block of `mtp`
/// (a file of its own, or the model's) and the `copies` of the model's files, when device `d` has `room[d]` bytes for expert slots:
/// its want as the store books it (`Layout::ram_wanted` over the slots each device's room
/// holds, as the store plans them), and its floor ([`TierWant::floor`]): the staging slots of
/// the reads the drives take at once (`plan_transit`, with one drive) and two slots of every
/// layer, the MTP block's included. What the server plans the K and V in RAM with, so that it
/// says what the tier gets as the books will give it.
pub fn tier_want(
    gguf: &Gguf,
    mtp: Option<&Gguf>,
    copies: &ares_io::ModelCopies,
    placement: &Placement,
    room: &[u64],
) -> Result<TierWant, OpenError> {
    let (architecture, config) = describe(gguf)?;
    let weights = (architecture.tensors)(gguf)?;
    let head = mtp.map(|file| block_of(architecture, file, gguf)).transpose()?;
    let device = (0..placement.n_devices()).find(|d| placement.part(&config, *d).head).unwrap_or(0);
    let experts = head.as_deref().map(|block| super::super::feed::MtpExperts { block, device });
    let (layout, _) = Layout::new(gguf, &config, &weights, placement, experts.as_ref())?;
    // The store lays its RAM slots out in the blocks its reader reads the files in.
    let block = read_block(gguf, mtp, copies)?;
    let want = layout.ram_wanted(placement, &layout.slot_vram(placement, room), block);
    Ok(TierWant { want, floor: layout.ram_floor(block) })
}

/// The bytes of expert slots each device of `placement` cannot do without: a
/// row's picks of every layer it holds slots for (what the store gives a layer
/// when the CPU serves what VRAM cannot take, [`StoreConfig::vram_floor`]) and
/// a tenth more for the rounding of slots. The drafters' bytes on the device
/// with the head ([`drafter_bytes`]) are no slots: the placement took them out
/// of that device's room already ([`Options::drafter_bytes`]).
pub fn slot_floors(config: &Shape, placement: &Placement) -> Vec<u64> {
    let all: u64 = placement.devices.iter().map(|d| d.experts).sum();
    let mut store = StoreConfig::new(1, config.experts().used as u32, Vec::new(), 0);
    store.cpu_serves = true;
    let per_slot = (store.vram_floor() as u64 * 11).div_ceil(10);
    placement
        .devices
        .iter()
        .map(|d| {
            // One expert of every layer the device holds slots for.
            let round = if placement.tensor.is_some() { all } else { d.experts };
            let round = round / config.experts().count.max(1) as u64;
            per_slot * round
        })
        .collect()
}

/// The most rows of a step the model is opened with.
const WIDE_ROWS: u32 = 4096;

/// The rows of a lent step are a multiple of this ([`widest_rows`]).
pub const ROW_GRAIN: u32 = 256;

/// The rows of the widest step from `asked` down to `own` that `fits` holds: `asked`, or the
/// largest multiple of [`ROW_GRAIN`] (of `own` where that is less) below it that fits, or
/// `own` when no more rows do. `fits` must hold for fewer rows wherever it holds for more (the
/// scratch grows with the rows), so the rows are found by halving the range between them.
pub fn widest_rows<E>(
    own: u32,
    asked: u32,
    mut fits: impl FnMut(u32) -> Result<bool, E>,
) -> Result<u32, E> {
    if asked <= own {
        return Ok(own);
    }
    if fits(asked)? {
        return Ok(asked);
    }
    let grain = ROW_GRAIN.min(own).max(1);
    // `lo` grains fit (or are no more than `own`), `hi` grains do not.
    let (mut lo, mut hi) = (own / grain, asked.div_ceil(grain));
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if mid * grain <= own || fits(mid * grain)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((lo * grain).max(own))
}

/// The rows of the widest step a prompt read alone takes on `devices` placed as
/// `placement`: `asked`, or the largest multiple of 256 rows (`ROW_GRAIN`) below it whose
/// scratch the expert slots of every device can lend (`expert_store/scratch.rs`),
/// above `opts.part.own_rows()`; that if none is. `pages` is what the pools of K and
/// V hold, `page_bytes` a page on each device, as [`place`] gave them.
///
/// A device lends what the slots of its pools (each the layers whose experts take
/// slots of one size) hold above a row's picks of each of those layers (the store's
/// floor for a loan), a piece of each pool, in which the scratch is laid out without a
/// buffer cut by the end of a piece; a step of more rows also
/// keeps the rest of what it needs (its inputs, its exchange, its predictions,
/// about 50 KiB a row on Flash-Next against 0.5 to 0.7 MiB of scratch) for
/// good, which the slots lose, as do the parcels a split by layers hands the
/// residual over in (80 KiB a row on the receiving device); what is estimated
/// here leaves a tenth of the lendable room spare for what the plan of the
/// store takes besides (transit). What the drafters take on the device with the head the
/// placement has taken out of that device's slots already ([`Options::drafter_bytes`]).
pub fn batch_rows<B: MixtureGpu>(
    gguf: &Gguf,
    devices: &[B::Device],
    opts: &ModelOptions,
    placement: &Placement,
    pages: u32,
    page_bytes: &[u64],
    asked: u32,
) -> Result<u32, OpenError> {
    let (architecture, config) = describe(gguf)?;
    let weights = (architecture.tensors)(gguf)?;
    let (layout, _) = Layout::new(gguf, &config, &weights, placement, None)?;
    let own = opts.part.own_rows();
    // A layer keeps a row's picks while a loan runs (`ExpertStore::scratch_floor`); a store
    // without the CPU half (`Serve::Stream`) keeps a step's, which this does not count.
    let floor = config.experts().used as u64;
    // Per device: the bytes of a slot of each of its layers, and the slot size and the layers
    // of each slot size: a loan takes a piece of each pool, and the layers of one size are cut
    // into pools under the device's largest buffer (`expert_store::cut_pools`, #322).
    let rounds: Vec<(u64, Vec<(u64, usize)>)> = (0..devices.len())
        .map(|d| {
            let mut sizes: Vec<(u64, usize)> = Vec::new();
            for spec in layout.specs.iter().filter(|s| s.device == d && !s.drafter) {
                match sizes.iter_mut().find(|(size, _)| *size == spec.slot_bytes) {
                    Some((_, n)) => *n += 1,
                    None => sizes.push((spec.slot_bytes, 1)),
                }
            }
            (sizes.iter().map(|(size, n)| size * *n as u64).sum(), sizes)
        })
        .collect();
    let largest: Vec<u64> = devices.iter().map(ares_gpu::Device::max_buffer_bytes).collect();
    // Per device: its multiprocessors and the planner's configuration a frame there is sized for.
    let plans = devices
        .iter()
        .map(|device| Ok((B::multiprocessors(device), B::frame_plan(device)?)))
        .collect::<Result<Vec<_>, ModelError>>()?;
    let before = placement.taps_before(&opts.part.dflash_layers);
    widest_rows(own, asked.max(own), |rows| {
        let wide = Options { max_rows: rows, own_rows: own, ..opts.part.clone() };
        let narrow = Options { max_rows: own, own_rows: 0, ..opts.part.clone() };
        let fits = plans.iter().enumerate().all(|(d, &(mp, planner))| {
            let PartPlan { role, first, shares, head, peers } = placement.part(&config, d);
            let shape = PartShape { role, first, shares, head, peers };
            let (Ok(f), Ok(g)) = (
                Frame::new_for(&config, &wide, &shape, mp, &[], planner),
                Frame::new_for(&config, &narrow, &shape, mp, &[], planner),
            ) else {
                return false;
            };
            let plan = &placement.devices[d];
            // A split by layers hands the residual of a step's rows to the next
            // device in a ring of two parcels, which the receiver holds.
            let lanes = if placement.tensor.is_none() && d > 0 {
                2 * u64::from(rows - own) * config.wide() as u64 * 4
            } else {
                0
            };
            // A device that gives taps to the drafter on the head's holds them for a whole step.
            let taps = before.get(d).map_or(0, Vec::len);
            let held = held_tap_bytes(taps, rows - own, config.n_embd as u32);
            let extra = f.step_bytes(&wide).saturating_sub(g.step_bytes(&narrow)) + lanes + held;
            let pool = u64::from(pages) * page_bytes.get(d).copied().unwrap_or(0);
            let room = plan.slots.saturating_sub(pool + extra);
            let (all, sizes) = &rounds[d];
            let pieces = lend_pieces(room / (*all).max(1), floor, sizes, largest[d]);
            Frame::new_for(&config, &wide, &shape, mp, &pieces, planner)
                .is_ok_and(|f| f.lent_pieces().is_some())
        });
        Ok(fits)
    })
}

/// What each pool of a device lends, the largest first, where each of its layers has `slots`
/// slots and keeps `floor` of them during a loan: the layers of each slot size in `sizes` (the
/// size and the layers of it) are cut into pools under `largest` bytes as the store cuts them
/// ([`cut_pools`]), and a tenth of each piece is left for what the store's plan takes besides.
fn lend_pieces(slots: u64, floor: u64, sizes: &[(u64, usize)], largest: u64) -> Vec<u64> {
    let mut pieces = Vec::new();
    for (stride, layers) in sizes {
        let mut counts = vec![usize::try_from(slots).unwrap_or(usize::MAX); *layers];
        for pool in cut_pools(*stride, &mut counts, largest) {
            let lent: u64 = pool.iter().map(|i| (counts[*i] as u64).saturating_sub(floor)).sum();
            pieces.push(lent * stride / 10 * 9);
        }
    }
    pieces.sort_unstable_by(|a, b| b.cmp(a));
    pieces
}

/// Where the layers of the model in `gguf` would go on `devices` with `opts`,
/// and the bytes one page of the pools would take on each device. Nothing is
/// kept on the devices; the placement of devices that share every layer
/// measures a read of a stream mixer on each and, unless `opts.spread` gives
/// the workers' role, times the roles with parts opened for the trial and
/// closed again, and under `Spread::Trial` the split by layers beside them
/// (`roles.rs`): the placement's `Placement::trial` says what that found. A
/// caller that places the model again pins the choice.
pub fn place<B: MixtureGpu>(
    gguf: &Gguf,
    devices: &[B::Device],
    opts: &ModelOptions,
) -> Result<(Placement, Vec<u64>), OpenError> {
    let (architecture, config) = describe(gguf)?;
    let weights = (architecture.tensors)(gguf)?;
    place_in::<B>(gguf, &config, &weights, devices, opts)
}

/// What a page takes on each device of `placement`: the converted entries of
/// K and V of its attention layers, and the indexer's keys, with those of the MTP
/// block on the device with the head ([`Options::mtp_block`]). The first lies in
/// host memory for a page beyond VRAM ([`Options::near_pages`]), the second in
/// VRAM for every page.
pub fn page_parts<B: MixtureGpu>(
    gguf: &Gguf,
    devices: &[B::Device],
    opts: &ModelOptions,
    placement: &Placement,
) -> Result<Vec<(u64, u64)>, OpenError> {
    let multiprocessors: Vec<u32> = devices.iter().map(|d| B::multiprocessors(d)).collect();
    page_parts_for(&describe(gguf)?.1, &multiprocessors, &opts.part, placement)
}

/// What a page takes of the MTP block of `opts` on a device, which has the `head` or has not.
fn block_page(opts: &Options, head: bool) -> Result<(u64, u64), OpenError> {
    match opts.mtp_block.as_ref().filter(|_| head) {
        Some(block) => Ok(block.page_parts(opts)?),
        None => Ok((0, 0)),
    }
}

/// [`page_parts`] on devices that are not open, of which the multiprocessors
/// are known.
pub fn page_parts_for(
    config: &Shape,
    multiprocessors: &[u32],
    opts: &Options,
    placement: &Placement,
) -> Result<Vec<(u64, u64)>, OpenError> {
    let mut parts = Vec::with_capacity(multiprocessors.len());
    for (index, multiprocessors) in multiprocessors.iter().enumerate() {
        let PartPlan { role, first, shares, head, peers } = placement.part(config, index);
        let shape = PartShape { role, first, shares, head, peers };
        let (kv, keys) = Frame::new(config, opts, &shape, *multiprocessors)?.page_parts();
        let block = block_page(opts, head)?;
        parts.push((kv + block.0, keys + block.1));
    }
    Ok(parts)
}

/// Where the model of `gguf` would go on devices that are not open, by what
/// is known of them: their `memory`, whether two of them share every layer and
/// how they reach each other (`shared`: the load's choice, by default where each
/// can write the other's memory), and which is the faster. Layer `bounds` given (the first
/// layer of every device and the number of layers) place the layers there, as a load does
/// ([`ModelOptions::bounds`]). A plan by numbers: devices that share every layer are given a
/// nominal choice, the faster one the mixer with its even share of the recurrent heads, and a
/// split by layers without bounds follows the devices' memory, where a load measures them.
pub fn place_for<C: ares_gpu::PlanConfig>(
    gguf: &Gguf,
    config: &Shape,
    opts: &Options,
    memory: &[DeviceMemory<C>],
    shared: Option<ares_gpu::Route>,
    bounds: Option<&[usize]>,
    faster: usize,
) -> Result<Placement, OpenError> {
    let weights = (architectures::read(gguf)?.tensors)(gguf)?;
    if let Some(bounds) = bounds {
        return Ok(Placement::at(config, &weights, opts, memory, bounds)?);
    }
    Ok(
        if let Some(route) = shared
            .filter(|_| memory.len() >= 2 && unshared(config).is_none())
            .filter(|_| reads_fused(config, &weights, opts.lora.as_ref()))
        {
            let choice = TensorChoice {
                mixer: faster.min(memory.len() - 1),
                core_share: 1.0 / memory.len() as f64,
                shared_on_mixer: false,
                worker_shares: Vec::new(),
            };
            Placement::tensor(config, &weights, opts, memory, &choice, route, &[])?
        } else {
            Placement::plan(config, &weights, opts, memory)?
        },
    )
}

pub(super) fn place_in<B: MixtureGpu>(
    gguf: &Gguf,
    config: &Shape,
    weights: &Tensors<'_>,
    devices: &[B::Device],
    opts: &ModelOptions,
) -> Result<(Placement, Vec<u64>), OpenError> {
    let Chosen { placement, memory, .. } = choose::<B>(gguf, config, weights, devices, opts)?;
    let pages = u64::from(opts.part.pages());
    let mut page_bytes = Vec::with_capacity(devices.len());
    for (index, memory) in memory.iter().enumerate() {
        let PartPlan { role, first, shares, head, peers } = placement.part(config, index);
        let shape = PartShape { role, first, shares, head, peers };
        let (mp, plan) = (memory.multiprocessors, memory.plan);
        let frame = Frame::new_for(config, &opts.part, &shape, mp, &[], plan)?;
        // The MTP block's pages lie in a pool of its own, which its bytes count.
        page_bytes.push(frame.pool_bytes().div_ceil(pages));
    }
    Ok((placement, page_bytes))
}

#[cfg(test)]
mod widest_tests {
    use super::*;

    #[test]
    fn the_widest_step_is_a_multiple_of_the_grain_that_fits() {
        let fits = |most: u32| move |rows: u32| Ok::<bool, ()>(rows <= most);
        assert_eq!(widest_rows(512, 8192, fits(9000)), Ok(8192));
        assert_eq!(widest_rows(512, 8192, fits(3700)), Ok(3584));
        assert_eq!(widest_rows(512, 8192, fits(767)), Ok(512));
        assert_eq!(widest_rows(512, 8192, fits(768)), Ok(768));
        assert_eq!(widest_rows(512, 512, fits(0)), Ok(512));
        assert_eq!(widest_rows(512, 1000, fits(999)), Ok(768));
        // A part that keeps scratch for fewer rows than the grain takes its own as the grain.
        assert_eq!(widest_rows(8, 32, fits(20)), Ok(16));
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use ares_cuda::vram::VramLimit;

    #[test]
    fn a_device_under_a_cap_sizes_its_step_as_a_card_of_that_size() {
        const GIB: u64 = 1 << 30;
        assert_eq!(memory_of(12 * GIB, None), 12 * GIB);
        assert_eq!(memory_of(12 * GIB, Some(VramLimit::Cap(4 * GIB))), 4 * GIB);
        assert_eq!(memory_of(12 * GIB, Some(VramLimit::Cap(16 * GIB))), 12 * GIB);
        // A reserve for other programs is no smaller card.
        assert_eq!(memory_of(12 * GIB, Some(VramLimit::Reserve(GIB))), 12 * GIB);
    }
}

#[cfg(test)]
mod tests {
    use ares_gpu::CacheFormat;

    use super::*;

    /// Pass rows are cleared where the model cannot read prompts layer by layer (exact K/V
    /// tiles, own rows below a micro-batch, a DFlash drafter), and where no pass is wider than
    /// the own rows; the frames of such a model keep the wide lent step's layout.
    #[test]
    fn pass_rows_are_used_only_when_a_pass_can_run() {
        let opts = Options {
            max_rows: 64,
            own_rows: 16,
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            ..Options::default()
        };
        assert_eq!(pass_rows_in_effect(512, &opts, false), 512);
        assert_eq!(pass_rows_in_effect(16, &opts, false), 0);
        assert_eq!(pass_rows_in_effect(8, &opts, false), 0);
        assert_eq!(pass_rows_in_effect(512, &opts, true), 0);
        let own8 = Options { own_rows: 8, ..opts.clone() };
        assert_eq!(pass_rows_in_effect(512, &own8, false), 0);
        let exact = Options { kv: (CacheFormat::Q4, CacheFormat::Q4), ..opts.clone() };
        assert_eq!(pass_rows_in_effect(512, &exact, false), 0);
    }

    /// The 35B's 40 layers of slots of 1231904 bytes, 243 slots each (12 GiB on a 16 GB card):
    /// one piece without a limit, three under RADV's largest buffer of 4 GiB, which lend as
    /// much in all (#322).
    #[test]
    fn the_lend_pieces_follow_the_pools_cut_by_the_largest_buffer() {
        let sizes = [(1_231_904u64, 40usize)];
        let one = lend_pieces(243, 8, &sizes, u64::MAX);
        assert_eq!(one.len(), 1);
        let cut = lend_pieces(243, 8, &sizes, 4_294_967_292);
        assert_eq!(cut.len(), 3);
        assert!(cut.windows(2).all(|w| w[0] >= w[1]));
        let sum: u64 = cut.iter().sum();
        assert!(one[0] - sum < 3 * 10, "{} against {sum}", one[0]);
    }
}
