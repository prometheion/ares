//! What is decided before a model is loaded: how the weights are shared out
//! among the devices and how much sequence state the memory they report
//! holds.
//!
//! Everything here is arithmetic over numbers the devices and the model file
//! give. Nothing touches a device, so the rules can be tested without one.

use std::path::PathBuf;

use ares_api::Json;
use ares_core::units::Bytes;
use ares_cuda::{CacheFormat, PruneRule};

/// The cells of a page of sequence state: what the attention kernels store
/// per page-table entry.
pub const CELLS_PER_PAGE: u32 = ares_cuda::ENTRY_CELLS;

/// The most rows one sequence's window has when the operator names no number:
/// the rows one launch of the few-row weight kernels takes. Up to that many
/// rows a step reads the weights once; a ninth row is a second launch of
/// them, and the price of that is measured on the devices at load and decides
/// whether a longer window pays (it did not in the measurements of the model's
/// own MTP block). Rows of windows are VRAM, which is why the room for them
/// is a choice: each takes the inputs the model keeps for the commit, its
/// logits and a link of the MTP block's chain, about 5 MiB of the 27B
/// together. The window is not how long a draft is: that is chosen for every
/// step from the measured price and acceptance.
pub const DEFAULT_WINDOW: u32 = ares_cuda::MAX_BATCH;

/// The sequences that run at once when the operator names no number: an agent
/// and the sub-agents it starts beside it (the owner, 2026-11-24). Every
/// sequence takes memory for its recurrent state on the devices; further
/// requests wait in line. Measured on the 27B at 262144 cells over an RTX 4070
/// and an RTX 3060: four sequences cost 80 / 440 MiB more than two, and three to
/// eight requests at once all had their first token within 0.33 s.
pub const DEFAULT_PARALLEL: u32 = 4;

/// A single device is chosen for a model when it holds the weights and at
/// least this much context (or the model's own context, if that is less).
/// Below that a split over more devices is the better default.
pub const SINGLE_DEVICE_MIN_CONTEXT: u32 = 8192;

/// The device layer a model runs on (`--backend`): a fact about the machine, whose GPUs CUDA
/// runs (the classes it was tested on) or the Vulkan backend runs (every other GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cuda,
    Vulkan,
}

impl Backend {
    /// The backend's name in a device's name, as llama.cpp names devices: `CUDA0`, `Vulkan1`.
    pub fn device_prefix(self) -> &'static str {
        match self {
            Backend::Cuda => "CUDA",
            Backend::Vulkan => "Vulkan",
        }
    }

    /// The name of the device `ordinal` of this backend (its driver's number): `CUDA0`.
    pub fn device_name(self, ordinal: u32) -> String {
        format!("{}{ordinal}", self.device_prefix())
    }
}

/// The devices of a list as `--devices` names them: by the driver's number on the backend of
/// the load (`0,1`), or by name across backends as llama.cpp names them (`CUDA0,CUDA1`,
/// `Vulkan0`; the case of the backend's name does not matter). Gives the numbers in the order
/// named and the backend the names give. One list names devices of one backend (a model's parts
/// run on one), and either names or numbers.
pub fn device_names(value: &str) -> Result<(Vec<u32>, Option<Backend>), String> {
    let mut ordinals = Vec::new();
    let mut backend: Option<Option<Backend>> = None;
    for item in value.split(',').map(str::trim) {
        let digits = item.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let prefix = &item[..item.len() - digits.len()];
        let this = match prefix.to_ascii_lowercase().as_str() {
            "" => None,
            "cuda" => Some(Backend::Cuda),
            "vulkan" => Some(Backend::Vulkan),
            _ => {
                return Err(format!(
                    "{item:?} is no device: a number (0) or a name (CUDA0, Vulkan0)"
                ));
            }
        };
        let ordinal: u32 = digits.parse().map_err(|_| {
            format!("{item:?} is no device: a number (0) or a name (CUDA0, Vulkan0)")
        })?;
        match backend {
            Some(seen) if seen != this => {
                return Err(match (seen, this) {
                    (Some(a), Some(b)) => format!(
                        "it names devices of two backends ({} and {}); a model's parts run on one \
                         backend",
                        a.device_prefix(),
                        b.device_prefix()
                    ),
                    _ => "it mixes names (CUDA0) and numbers (0): use one or the other".to_owned(),
                });
            }
            _ => backend = Some(this),
        }
        ordinals.push(ordinal);
    }
    Ok((ordinals, backend.flatten()))
}

/// How a model is spread over the devices, as an operator names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitKind {
    /// Everything on one device.
    Single,
    /// Every device holds a slice of every block.
    Tensor,
    /// Every device holds a range of blocks.
    Layer,
}

impl SplitKind {
    /// The name on the command line.
    pub fn name(self) -> &'static str {
        match self {
            SplitKind::Single => "single",
            SplitKind::Tensor => "tensor",
            SplitKind::Layer => "layer",
        }
    }
}

/// A model drafter, as the operator names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Drafter {
    /// `mtp`: the model's MTP block (multi-token prediction), from the model
    /// file or, where that carries none, the official one of the model.
    Mtp,
    /// `dflash`: the model's official DFlash drafter.
    Dflash,
    /// A drafter from a file of its own: a DFlash2 drafter (architecture
    /// `dflash`), or the MTP block of a model whose file carries none.
    File(PathBuf),
}

/// What a mixture of experts does with a pick whose expert only the SSD holds
/// (`--expert-prune RULE:THRESHOLD`): `rule` for the picks from the
/// `from_rank`-th of a row on (1 the strongest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPrune {
    pub rule: PruneRule,
    pub from_rank: u32,
}

/// The most bytes the prompt cache takes on SSD when `--cache-size` does not
/// say: room for the state of about a million tokens of the largest model the
/// engine runs today, and little enough to be no surprise on a drive whose
/// size the operator did not state.
pub const DEFAULT_CACHE_SIZE: u64 = 32 << 30;

/// What the operator asked for. `None` means "decide from the devices and
/// the model".
#[derive(Debug, Clone, PartialEq)]
pub struct LoadOptions {
    /// The GGUF file (any part of a split model). For a model by name its
    /// name, until the loader looks up where its file is (`crate::names`).
    pub model: PathBuf,
    /// The model of the table `--model` names, where it is no file.
    pub named: Option<&'static ares_hub::Named>,
    /// The quant of a model by name; `None`: the one recommended for the
    /// machine.
    pub quant: Option<String>,
    /// Where models by name are kept. `None`: `ares/models` in the user's
    /// data directory.
    pub models_dir: Option<PathBuf>,
    /// The id the model is served under: the name of its section in a preset
    /// file. `None`: the file's name without its extension.
    pub name: Option<String>,
    /// The device layer the model runs on; `None`: CUDA where its driver reports a device of
    /// a class this build runs, else Vulkan.
    pub backend: Option<Backend>,
    /// The devices to use, by the driver's index (CUDA's, or the Vulkan loader's), in the
    /// order `--devices` names them: the first is the main device.
    pub devices: Option<Vec<u32>>,
    /// The backend `--devices` named its devices on, when it named them by name (`CUDA0`,
    /// `Vulkan1`, [`device_names`]); `None` for the driver's numbers alone.
    pub device_backend: Option<Backend>,
    pub split: Option<SplitKind>,
    /// Each device's share of the weights under a split.
    pub shares: Option<Vec<f64>>,
    /// Where a tensor split puts the KV heads of the attention blocks, with
    /// their K and V and their attention work; the rest of the model follows
    /// `shares`. The engine's way is [`AttentionShares::ByContext`], which
    /// `--context` steers (the owner, 2026-11-22: no option of its own);
    /// shares given are for tests and measurements.
    pub attention: AttentionShares,
    /// Tokens of sequence state the engine holds for all sequences together.
    pub context: Option<u32>,
    /// Sequences that run at once.
    pub parallel: Option<u32>,
    /// The storage formats of K and of V.
    pub kv: Option<(CacheFormat, CacheFormat)>,
    /// The most host RAM the engine may use, in bytes.
    pub ram: Option<u64>,
    /// The directory in which the prompt cache keeps state on SSD. `None`:
    /// the cache lives in the devices and in RAM alone.
    pub cache: Option<PathBuf>,
    /// The most bytes everything in that directory may take
    /// ([`DEFAULT_CACHE_SIZE`]).
    pub cache_size: Option<u64>,
    /// The model drafters that take part. `None`: every one that is
    /// available (the model's MTP block, if the file has one; for a model by
    /// name the official one where it has none). An empty list: none, and with
    /// none the engine does not speculate at all. The n-gram drafter takes part
    /// with them and never alone.
    pub drafters: Option<Vec<Drafter>>,
    /// The most rows of one sequence's window ([`DEFAULT_WINDOW`]).
    pub window: Option<u32>,
    /// The most rows of the step a prompt read alone takes (llama.cpp's
    /// logical batch): above `ubatch` only for a mixture of experts, whose
    /// expert slots lend the VRAM of such a step for its time. `None`: the
    /// model's default.
    pub batch: Option<u32>,
    /// The most rows of a step in the memory the model keeps for good
    /// (llama.cpp's physical batch), and of a piece of prompt while another
    /// request waits. `None`: what the devices' memory allows.
    pub ubatch: Option<u32>,
    /// A file with the token ids the model's MTP block may propose.
    pub draft_vocabulary: Option<PathBuf>,
    /// Variables of the chat template.
    pub chat_variables: Vec<(String, Json)>,
    /// A file with a chat template that takes the place of the model file's.
    pub chat_template: Option<PathBuf>,
    /// The most requests that may wait for a sequence while every sequence
    /// runs. `None`: a request waits until it runs.
    pub queue: Option<u32>,
    /// The rate in tokens per second every generating sequence keeps while
    /// prompts are read (`RuntimeConfig::generation_floor`). `None`: the
    /// runtime's default.
    pub generation_floor: Option<f64>,
    /// The longest one step may take, in seconds (`RuntimeConfig::watchdog`;
    /// 0: no watch). `None`: the runtime's default.
    pub watchdog: Option<u64>,
    /// Log a profile of the steps every this many steps of a device
    /// (`ares_runtime::ProfileLog`; on Vulkan with the device's timestamps). `None`: none.
    pub step_profile: Option<u32>,
    /// Pruning of the picks of a mixture of experts that only the SSD holds.
    /// `None`: none, the output as the model gives it.
    pub expert_prune: Option<ExpertPrune>,
    /// The projector the model reads images through (`--mmproj`): the image
    /// tower's GGUF beside the model's. `None`: the model reads no images.
    pub mmproj: Option<PathBuf>,
    /// Where the projector's weights stay between images.
    pub mmproj_weights: ProjectorWeights,
    /// The most rows (tokens) one image becomes; a larger image is shrunk to
    /// fit ([`IMAGE_MAX_TOKENS`] by default, as llama.cpp).
    pub image_max_tokens: u32,
}

/// The fewest and the most rows an image becomes: llama.cpp's limits for this
/// projector. `--image-max-tokens` lowers the most.
pub const IMAGE_MIN_TOKENS: u32 = 8;
pub const IMAGE_MAX_TOKENS: u32 = 4096;

/// Where a projector's weights stay between images (`--mmproj-weights`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ProjectorWeights {
    /// In page-locked RAM, inside `--ram`, uploaded block by block for every
    /// new image (the owner's choice, 2026-11-16: VRAM is worth more as
    /// context).
    #[default]
    Ram,
    /// In VRAM, which the context gives up.
    Vram,
}

impl LoadOptions {
    /// Everything left to the devices and the model.
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            named: None,
            quant: None,
            models_dir: None,
            name: None,
            backend: None,
            devices: None,
            device_backend: None,
            split: None,
            shares: None,
            attention: AttentionShares::ByContext,
            context: None,
            parallel: None,
            kv: None,
            ram: None,
            cache: None,
            cache_size: None,
            drafters: None,
            window: None,
            batch: None,
            ubatch: None,
            draft_vocabulary: None,
            chat_variables: Vec::new(),
            chat_template: None,
            queue: None,
            generation_floor: None,
            watchdog: None,
            step_profile: None,
            expert_prune: None,
            mmproj: None,
            mmproj_weights: ProjectorWeights::Ram,
            image_max_tokens: IMAGE_MAX_TOKENS,
        }
    }
}

/// Where a tensor split puts the KV heads of the attention blocks.
#[derive(Debug, Clone, PartialEq)]
pub enum AttentionShares {
    /// Each device's share, as given.
    Given(Vec<f64>),
    /// Where the context finds room: the heads follow the weights as far as
    /// the context wanted (the one asked for, or the model's own) fits that
    /// way, and move to the devices with room as far as it needs; when it
    /// cannot fit at all, the shares with which the devices hold the most
    /// (`ares_model::qwen35::device::Estimate::attention_for_context`).
    ByContext,
}

/// Each device's share of the weights when the operator names none: in
/// proportion to the bound on its memory bandwidth that the device reports
/// (the width of its memory interface times its clock).
///
/// A generating sequence is bound by reading the weights, and the devices of
/// a tensor split meet at every sum, so each should take as long for its
/// slice as the others. The reported bound is the one fact about that speed
/// a device gives without a measurement; shares measured at load would be
/// better and are not built. A device that reports nothing gets the mean of
/// the others, and equal shares result when none reports anything.
pub fn shares_by_bandwidth(bandwidths: &[f64]) -> Vec<f64> {
    let known: Vec<f64> =
        bandwidths.iter().copied().filter(|b| b.is_finite() && *b > 0.0).collect();
    let mean = if known.is_empty() { 1.0 } else { known.iter().sum::<f64>() / known.len() as f64 };
    let filled: Vec<f64> =
        bandwidths.iter().map(|b| if b.is_finite() && *b > 0.0 { *b } else { mean }).collect();
    let total: f64 = filled.iter().sum();
    filled.iter().map(|b| b / total).collect()
}

/// What a device has to give and what a model takes of it, in bytes: the
/// input of [`pages_that_fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Room {
    /// Free memory of the device, less what is left unreserved.
    pub usable: u64,
    /// What the model takes whatever the context is: weights and the scratch
    /// of a step.
    pub fixed: u64,
    /// Recurrent state of one sequence.
    pub per_sequence: u64,
    /// One page of K and V.
    pub per_page: u64,
    /// The most bytes of one buffer the device makes (`ares_gpu::Device::max_buffer_bytes`:
    /// Vulkan's `maxBufferSize`, 4 GiB on Mesa's Intel driver): the pool's pages are one
    /// buffer (#257).
    pub largest_buffer: u64,
}

/// The pages of sequence state that fit on every device next to the model
/// and the state of `parallel` sequences, and in one buffer of each (the pool
/// is one buffer a device: a Vulkan device makes none larger than its
/// `maxBufferSize`, #257). 0 when a device cannot even hold the model.
pub fn pages_that_fit(rooms: &[Room], parallel: u32) -> u32 {
    rooms
        .iter()
        .map(|room| {
            let taken = room.fixed + room.per_sequence * u64::from(parallel);
            match (room.usable.checked_sub(taken), room.per_page) {
                (None, _) => 0,
                // A device without attention blocks holds no pages.
                (Some(_), 0) => u32::MAX,
                (Some(left), per_page) => {
                    u32::try_from(left.min(room.largest_buffer) / per_page).unwrap_or(u32::MAX)
                }
            }
        })
        .min()
        .unwrap_or(0)
}

/// The pages a pool needs to hold `tokens` tokens of state in `parallel`
/// sequences: the last page of every sequence may be partly used.
pub fn pool_pages(tokens: u32, parallel: u32) -> u32 {
    tokens.div_ceil(CELLS_PER_PAGE).saturating_add(parallel)
}

/// The tokens of state a pool of `pages` pages is sure to hold in `parallel`
/// sequences: the inverse of [`pool_pages`].
pub fn pool_tokens(pages: u32, parallel: u32) -> u32 {
    pages.saturating_sub(parallel).saturating_mul(CELLS_PER_PAGE)
}

/// How the attention layers of a model read their K and V, from the metadata of its file: what
/// decides where K and V lie, for every pipeline (a mixture's and a dense model's alike).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    /// Every cell of the context, every step: what a step reads grows with the context, so K
    /// and V lie in VRAM, where the step reads them.
    Full,
    /// An indexer picks the cells a row reads (`<architecture>.attention.indexer.top_k`, the
    /// sparse attention of the qwen4 models, QSA): a step reads the same bytes of K and V
    /// whatever the context, and its indexer scores the keys of every cell. Its K and V lie in
    /// page-locked RAM as the sequences grow into them, as many of the first pages in VRAM as
    /// pay ([`near_pages`]), and the indexer's keys of every page in VRAM (the owner's design of
    /// 2026-12-06): the VRAM they would take is the experts' on a mixture, the weights' on a
    /// dense model.
    Indexed,
}

impl AttentionKind {
    /// The kind of the model of `gguf`: indexed where its metadata names an indexer's budget of
    /// cells under its architecture, full otherwise.
    pub fn of(gguf: &ares_gguf::Gguf) -> Self {
        let indexed = gguf
            .architecture()
            .is_some_and(|arch| gguf.get(&format!("{arch}.attention.indexer.top_k")).is_some());
        if indexed { Self::Indexed } else { Self::Full }
    }

    /// Whether K and V lie in page-locked RAM (all pages but the near ones, [`near_pages`]).
    pub fn kv_in_ram(self) -> bool {
        self == Self::Indexed
    }

    /// The pages of a pool of `pages` whose K and V lie in VRAM when the rest lie in RAM, where
    /// `near` pay to stay there ([`near_pages`]), or `None` when all of them lie in VRAM.
    pub fn near_pages(self, near: u32, pages: u32) -> Option<u32> {
        let near = near.clamp(1, pages.max(1));
        (self.kv_in_ram() && near < pages).then_some(near)
    }
}

/// What a page of K and V costs and gains on one device that holds attention layers, for
/// [`near_pages`]: measured at load where it is a price
/// (`ares_model::qwen4exp::device::near_price`, and the drive's rate where the tier of experts
/// cannot hold what it wants), the rest from the placement and the plan of the RAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearPrice {
    /// Seconds a decode row's attention takes more for a cell of one layer it reads from
    /// page-locked RAM than from VRAM (measured).
    pub far_cell: f64,
    /// The attention layers of the device, whose K and V of a page it keeps.
    pub layers: u32,
    /// The bytes of VRAM a page's K and V take on the device.
    pub page_bytes: u64,
    /// The bytes of an expert, and the seconds a miss of the device's expert slots costs where
    /// it is served from ([`miss_price`]). 0 bytes for a model without experts, whose VRAM
    /// gains nothing as slots.
    pub expert_bytes: u64,
    pub miss: f64,
    /// The first pages whose VRAM the device's slots do not need: where the room for slots
    /// beside the indexer's keys holds every expert of its layers, the VRAM of so many pages
    /// spares no miss. 0 where the slots hold fewer than all.
    pub free_pages: u32,
}

/// What a miss of the expert slots costs on average where the tier of experts in page-locked RAM
/// holds `held` of what it wants (1 where it holds all, [`KvRam::tier_held`]): an expert's
/// `upload` from page-locked RAM, and for the rest, the experts that no tier holds, a read of
/// `expert_bytes` from the drive at `drive_rate` bytes a second before it. A read from the drive
/// is many times an upload (#194: 2 MiB at 3 GB/s is about 0.7 ms against 85 us), so where the
/// RAM is short a slot in VRAM spares much more. The heat of the experts is taken as even (the
/// tier holds the hottest, so fewer misses go to the drive than its share of the bytes): the
/// gain is the larger for it, and the near pages the fewer.
pub fn miss_price(upload: f64, expert_bytes: u64, held: f64, drive_rate: Option<f64>) -> f64 {
    let drive =
        drive_rate.filter(|rate| *rate > 0.0).map_or(0.0, |rate| expert_bytes as f64 / rate);
    upload + (1.0 - held.clamp(0.0, 1.0)) * drive
}

/// How many pages of K and V stay in VRAM, and why ([`near_pages`]).
#[derive(Debug, Clone, PartialEq)]
pub struct NearPlan {
    /// The pages of the pool from the first whose K and V lie in VRAM; at least page 0, which
    /// the devices' page tables name before a driver writes them.
    pub pages: u32,
    /// What a page of K and V in RAM costs a decode row in attention where the row reads all of
    /// it (a context within what the indexer reads whole), in seconds, over all devices.
    pub cost: f64,
    /// What its VRAM gains a decode row as expert slots, in seconds of misses spared, over all
    /// devices whose slots do not hold every expert.
    pub gain: f64,
    /// The first pages whose VRAM no device's slots need ([`NearPrice::free_pages`]), which stay
    /// near whatever they cost.
    pub free: u32,
    /// The context in tokens up to which a page in VRAM pays (`None`: at every context).
    pub pays_to: Option<u64>,
}

/// The pages of K and V that stay in VRAM where the attention is indexed: as many of the first
/// pages as pay (the owner, 2026-12-06, #195 option (b); the first input of #211), by what
/// `prices` measured on the devices. A page in RAM costs a decode row the cells of it the row
/// reads, each `far_cell` more on each attention layer; a row reads at most `read_cells` cells
/// of a layer (the indexer's dense limit), so at a context of `n` tokens it reads
/// `read_cells / n` of a page, and all of it within `read_cells`. The page's VRAM as expert
/// slots spares each of them `pick_share` misses a row (a layer's picks over its experts: the
/// slot of an expert picked as often as any, more than the coldest slot the tier gives up is
/// picked), each at the price of a miss where it is served from ([`miss_price`]: an upload, and
/// a read from the drive for the experts no tier holds); a device whose slots hold every expert
/// gains nothing from the VRAM of its first `free_pages`. So a page in VRAM pays at contexts up
/// to `read_cells * cost / gain` tokens, and the pages of a sequence that long stay near; none
/// but page 0 (and the free ones) when the cost does not beat the gain even where a row reads
/// all of a page. `most` caps it: the pool's pages, and what VRAM has room for
/// ([`near_room`]). A model without experts gains nothing from the VRAM and keeps `most`.
pub fn near_pages(prices: &[NearPrice], read_cells: u32, pick_share: f64, most: u32) -> NearPlan {
    let page = f64::from(CELLS_PER_PAGE);
    let cost: f64 = prices.iter().map(|p| page * p.far_cell * f64::from(p.layers)).sum();
    let slots = || prices.iter().filter(|p| p.expert_bytes > 0);
    let gain_of = |p: &NearPrice| p.page_bytes as f64 / p.expert_bytes as f64 * pick_share * p.miss;
    // What the `n`th page gains: the devices whose free pages it is beyond.
    let gain_at = |n: u32| slots().filter(|p| n > p.free_pages).map(gain_of).sum::<f64>();
    let pays = |n: u32| {
        let gain = gain_at(n);
        gain <= 0.0 || (cost > gain && f64::from(n) * page <= f64::from(read_cells) * cost / gain)
    };
    let most = most.max(1);
    let gain: f64 = slots().map(gain_of).sum();
    let free = slots().map(|p| p.free_pages).min().unwrap_or(u32::MAX);
    let pays_to = match gain {
        g if g <= 0.0 => None,
        g if cost <= g => Some(0),
        g => Some((f64::from(read_cells) * cost / g) as u64),
    };
    // `pays` holds up to some page and not beyond it: the gain grows with the page, the cost
    // does not.
    let (mut lo, mut hi) = (1, most);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if pays(mid) { lo = mid } else { hi = mid - 1 }
    }
    NearPlan { pages: lo, cost, gain, free: free.min(most), pays_to }
}

/// The share of the room above the slots' floors that the near pages of K and V may take at
/// most ([`near_room`]): as the indexer's keys of the model's own context ([`KEYS_SHARE`]), the
/// experts keep at least as much again.
pub const NEAR_SHARE: u64 = 2;

/// The most pages of K and V that may stay in VRAM ([`near_pages`]'s `most`), from the first: page
/// 0, which they keep whatever the plan, and a [`NEAR_SHARE`]th of what is left on every device
/// above the slots' floors (`room`, `floor` and `parts` as for [`key_pages`]) once page 0 and the
/// indexer's keys of `wanted` pages take their room, the keys counted at the `share` that
/// [`key_pages`] fits them with. So the near pages never make the context the keys fit shorter
/// than `wanted` where page 0 alone would not (review 1 of the near pages: counted at a share of
/// 1 while the keys were fitted at [`KEYS_SHARE`], they cut the model's own context of the 35B
/// by up to a quarter on a card with 2.6 GiB above the floor, while the outlook named all of it).
pub fn near_room(
    room: &[u64],
    floor: &[u64],
    parts: &[(u64, u64)],
    wanted: u32,
    share: u64,
) -> u32 {
    let more = room
        .iter()
        .zip(floor)
        .zip(parts)
        .filter(|(_, (kv, _))| *kv > 0)
        .map(|((room, floor), (kv, keys))| {
            let keys = keys.saturating_mul(u64::from(wanted)).saturating_mul(share.max(1));
            let left = room.saturating_sub(floor + kv + keys);
            u32::try_from(left / NEAR_SHARE / kv).unwrap_or(u32::MAX)
        })
        .min()
        .unwrap_or(0);
    more.saturating_add(1).min(wanted.max(1))
}

/// The share of the room above the slots' floors that the indexer's keys of the
/// model's own context may take on a device when the operator named no context
/// ([`key_pages`]): the experts keep at least as much again above their floor.
pub const KEYS_SHARE: u64 = 2;

/// The most pages whose indexer keys fit in VRAM on every device: `room[d]` is
/// what device `d` has for expert slots with no context, `floor[d]` the slots
/// its layers cannot do without, `parts[d]` the bytes a page takes there in K
/// and V and in the indexer's keys. The keys take at most a `share`th of what
/// is above the floor: 1 for a context the operator named, [`KEYS_SHARE`] for
/// the model's own. A device without attention layers holds no keys.
pub fn key_pages(room: &[u64], floor: &[u64], parts: &[(u64, u64)], share: u64) -> u32 {
    room.iter()
        .zip(floor)
        .zip(parts)
        .filter(|(_, (_, keys))| *keys > 0)
        .map(|((room, floor), (_, keys))| {
            u32::try_from(room.saturating_sub(*floor) / share.max(1) / keys).unwrap_or(u32::MAX)
        })
        .min()
        .unwrap_or(u32::MAX)
}

/// The part of the free RAM ([`KvRam::free`]) that the K and V of the context take at least when
/// the operator named no context and the tier of experts wants more than they leave it: half, and
/// the tier and the prompt cache the other half. A dense model has no tier, and its K and V take
/// all of the free RAM: the prompt cache has what the sequences do not use.
pub const KV_RAM_SHARE: u64 = 2;

/// What the engine needs of its RAM to run beside the prompt cache's floor of checkpoints, as the
/// context is planned (before the model is built): the step record, the read-back buffers and the
/// parts' page-locked buffers. The loads measured took 1.6 to 85 MiB (2026-12-06, every model);
/// the budget that follows counts them exactly and says so ([`too_little_ram`]).
pub const RUN_RAM: u64 = 128 << 20;

/// Host RAM for the K and V of a model whose K and V lie in RAM ([`AttentionKind::Indexed`]):
/// what decides its context with the indexer's keys in VRAM ([`ContextPlan::new`]), the same for
/// a mixture and a dense model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRam {
    /// What the engine may page-lock beside what it needs to run (its step buffers and the prompt
    /// cache's floor): `--ram`, or what the machine has available less its headroom.
    pub free: u64,
    /// Whether `free` follows `--ram` (else the machine), for the log.
    pub named: bool,
    /// What the tier of experts can use, as the store books its want; 0 for a dense model.
    pub tier: u64,
    /// What the tier of experts keeps however short the RAM is (its staging slots and the
    /// fewest slots of its layers): the K and V of running sequences cannot take it.
    pub tier_floor: u64,
    /// The K and V of one page in RAM, over all devices.
    pub per_page: u64,
    /// The first pages of the pool, whose K and V lie in VRAM ([`near_pages`]).
    pub near: u32,
}

impl KvRam {
    /// The RAM for K and V of a model whose K and V lie in RAM, for every pipeline: `ram` is what
    /// the engine may lock and whether `--ram` named it (else what the machine has available,
    /// less its headroom), less what the engine needs to run ([`RUN_RAM`] and the prompt cache's
    /// floor of `checkpoints`, [`ares_runtime::FLOOR_PLACES`] checkpoints of recurrent state);
    /// `tier` and `tier_floor` what the tier of experts wants and keeps (0 for a dense model);
    /// `per_page` what a page's K and V take in RAM over all devices. Page 0 alone is near
    /// ([`KvRam::with_near`]).
    pub fn new(
        (ram, named): (u64, bool),
        checkpoints: u64,
        (tier, tier_floor): (u64, u64),
        per_page: u64,
    ) -> Self {
        Self {
            free: ram.saturating_sub(RUN_RAM + checkpoints),
            named,
            tier,
            tier_floor: tier_floor.min(tier),
            per_page,
            near: 1,
        }
    }

    /// The same with the first `near` pages of the pool in VRAM ([`near_pages`]).
    pub fn with_near(self, near: u32) -> Self {
        Self { near: near.max(1), ..self }
    }

    /// The RAM the K and V of the context get when the operator names no context: what the tier
    /// of experts leaves, and at least a [`KV_RAM_SHARE`]th of the free RAM where the tier wants
    /// more, never the tier's floor.
    pub fn share(&self) -> u64 {
        let most = self.free.saturating_sub(self.tier_floor);
        self.free.saturating_sub(self.tier).max(self.free / KV_RAM_SHARE).min(most)
    }

    /// What the K and V of a pool of `pages` take in RAM at most.
    pub fn bytes(&self, pages: u32) -> u64 {
        u64::from(pages.saturating_sub(self.near)) * self.per_page
    }

    /// The most pages whose K and V `bytes` of RAM hold.
    pub fn pages_in(&self, bytes: u64) -> u32 {
        match self.per_page {
            0 => u32::MAX,
            per_page => {
                u32::try_from(bytes / per_page).unwrap_or(u32::MAX).saturating_add(self.near)
            }
        }
    }

    /// The share of what the tier of experts wants that the RAM holds beside the K and V of a
    /// pool of `pages` in use, at least its floor: 1 where it holds all of it (or the tier wants
    /// nothing), less where the experts the tier cannot hold are read from the drive whenever a
    /// step picks them. What a miss of the expert slots costs follows it ([`miss_price`]).
    pub fn tier_held(&self, pages: u32) -> f64 {
        if self.tier == 0 {
            return 1.0;
        }
        let left = self.free.saturating_sub(self.bytes(pages)).max(self.tier_floor);
        (left as f64 / self.tier as f64).min(1.0)
    }

    /// What a pool of `pages` leaves the tier of experts and the prompt cache once its K and V
    /// are all in use, and what it costs them: `None` when its K and V do not fit at all beside
    /// the tier's floor (they are required memory, and the tier keeps its floor: a request that
    /// reached them would end with a 507), else whether the pool is within [`KvRam::share`] and
    /// a line for the log that says what it costs.
    pub fn verdict(&self, pages: u32) -> Option<RamVerdict> {
        let bytes = self.bytes(pages);
        let left = self.free.checked_sub(bytes).filter(|left| *left >= self.tier_floor)?;
        let within = bytes <= self.share();
        let tier = match self.tier {
            0 => String::new(),
            want => format!(
                " (the tier of experts can use {}, {})",
                Bytes(want),
                if left >= want {
                    "all of it".to_owned()
                } else {
                    format!("{} of it", Bytes(left))
                }
            ),
        };
        let said = format!(
            "the K and V of the whole context take up to {} of the {} the engine may lock beside \
             what it needs to run{}, which leaves {} for {}{tier}",
            Bytes(bytes),
            Bytes(self.free),
            if self.named { "" } else { " (what the machine has available, less its headroom)" },
            Bytes(left),
            if self.tier > 0 {
                "the tier of experts and the prompt cache"
            } else {
                "the prompt cache"
            },
        );
        Some(RamVerdict { within, said })
    }
}

/// What a context costs the RAM ([`KvRam::verdict`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RamVerdict {
    /// Whether its K and V are within what the plan gives them by default ([`KvRam::share`]).
    pub within: bool,
    /// What it costs, for the log.
    pub said: String,
}

/// What bounds the context of the model's own a load holds less of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The pages that fit in VRAM: all of the state, or the indexer's keys.
    Vram,
    /// The K and V that the RAM holds ([`KvRam::share`]).
    Ram,
}

/// The context a model is served with: what was wanted and how much of it
/// the devices hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextPlan {
    /// The tokens of state for all sequences together that were wanted: the
    /// operator's `--context`, or the model's own context (its file's context
    /// length, the owner's rule of 2026-11-22) when none was named.
    pub wanted: u32,
    /// The tokens the pools are made for: what was wanted, or of the model's
    /// own context what the devices and the RAM hold when it does not fit (a
    /// context that was asked for and does not fit in VRAM is refused; one whose
    /// K and V are more than RAM gives them loads with a warning).
    pub held: u32,
    /// Whether the operator named the context.
    pub asked: bool,
    /// Where the K and V lie: in RAM (indexed attention, [`KvRam::near`] pages near), with the RAM
    /// they have, or all of the state in VRAM (`None`).
    pub ram: Option<KvRam>,
    /// What bounds the model's own context where the plan holds less of it.
    pub bound: Bound,
}

impl ContextPlan {
    /// The plan for `asked` tokens (`None`: the model's own context,
    /// `model_context`) when `pages_fit` pages fit on the devices beside the
    /// model with `parallel` sequences: in VRAM, or for a model whose K and V
    /// lie in RAM (`ram`) the pages whose indexer keys fit there; the K and V of
    /// the model's own context then take no more than [`KvRam::share`] of RAM. A
    /// context that was asked for is what was asked: one that does not fit in
    /// VRAM is refused as it was asked, and one whose K and V take more than the
    /// share warns ([`ContextPlan::ram_verdict`]). What fits of the model's own is
    /// rounded down to whole thousands of tokens (1024) when it is not all of it,
    /// so that the estimate behind it has a little slack.
    pub fn new(
        asked: Option<u32>,
        model_context: u32,
        pages_fit: u32,
        parallel: u32,
        ram: Option<KvRam>,
    ) -> Self {
        match asked {
            Some(context) => {
                Self { wanted: context, held: context, asked: true, ram, bound: Bound::Vram }
            }
            None => {
                let ram_fit = ram.map_or(u32::MAX, |ram| ram.pages_in(ram.share()));
                let bound = if ram_fit < pages_fit { Bound::Ram } else { Bound::Vram };
                let fits = pool_tokens(pages_fit.min(ram_fit), parallel);
                let held = if fits >= model_context {
                    model_context
                } else if fits >= 2048 {
                    fits / 1024 * 1024
                } else {
                    fits
                };
                Self { wanted: model_context, held, asked: false, ram, bound }
            }
        }
    }

    /// The tokens the pool is made for.
    pub fn context(&self) -> u32 {
        self.held
    }

    /// Whether the K and V lie in RAM.
    pub fn in_ram(&self) -> bool {
        self.ram.is_some()
    }

    /// What the context's K and V cost the RAM, for a model whose K and V lie in RAM: `None`
    /// for one whose state is all in VRAM, `Some(Err)` when the RAM cannot hold them at all
    /// (the load is refused: K and V are required memory), `Some(Ok)` with what they cost
    /// otherwise.
    pub fn ram_verdict(&self, parallel: u32) -> Option<Result<RamVerdict, String>> {
        let ram = self.ram?;
        let pages = pool_pages(self.held, parallel);
        Some(ram.verdict(pages).ok_or_else(|| {
            format!(
                "the K and V of {} tokens take up to {} of RAM, and the engine may lock {} beside \
                 what it needs to run{}{}",
                self.held,
                Bytes(ram.bytes(pages)),
                Bytes(ram.free),
                match ram.tier_floor {
                    0 => String::new(),
                    floor =>
                        format!(", of which the tier of experts keeps {} whatever", Bytes(floor)),
                },
                if ram.named {
                    ""
                } else {
                    " (what the machine has available, less its headroom; --ram names a limit)"
                }
            )
        }))
    }

    /// The least context a model is served with when the devices hold less of
    /// its own than that: [`SINGLE_DEVICE_MIN_CONTEXT`] tokens, or the model's
    /// own where that is less. `None` when the plan holds at least that, and
    /// always for a context the operator named: that one is what was asked,
    /// however small, and fails only where it does not fit.
    pub fn too_short(&self) -> Option<u32> {
        let least = SINGLE_DEVICE_MIN_CONTEXT.min(self.wanted);
        (!self.asked && self.held < least).then_some(least)
    }

    /// Why the context is what it is, for the plan's line in the log.
    pub fn why(&self) -> String {
        const RAM: &str = "K and V in page-locked RAM as the sequences grow into it, the \
                           indexer's keys of all of it in VRAM";
        let Some(ram) = self.ram else {
            return match (self.asked, self.held == self.wanted) {
                (true, _) => "as asked".into(),
                (false, true) => "the model's own context, all of it in VRAM".into(),
                (false, false) => format!(
                    "the model's own context is {} tokens and the devices' VRAM holds {} of \
                     them; this model's K and V do not move to RAM, so the context is what VRAM \
                     holds",
                    self.wanted, self.held
                ),
            };
        };
        let share = format!(
            "{} of RAM for K and V, {} of the {} the engine may lock beside what it needs to \
             run{}",
            Bytes(ram.share()),
            match ram.tier {
                0 => "all",
                tier if ram.free.saturating_sub(tier) < ram.free / KV_RAM_SHARE => "half",
                _ => "what the tier of experts leaves",
            },
            Bytes(ram.free),
            if ram.named { "" } else { " (what the machine has available, less its headroom)" },
        );
        match (self.asked, self.held == self.wanted, self.bound) {
            (true, _, _) => format!("as asked; {RAM}"),
            (false, true, _) => format!("the model's own context; {RAM}"),
            (false, false, Bound::Vram) => format!(
                "the model's own context is {} tokens, and the indexer's keys of {} of them \
                 fit in VRAM beside the experts' slots (at most half of the room above the \
                 slots' floor); {RAM}; name a context with --context to take more",
                self.wanted, self.held
            ),
            (false, false, Bound::Ram) => format!(
                "the model's own context is {} tokens, and the RAM holds the K and V of {} of \
                 them ({share}); {RAM}; name a context with --context to take more, or a larger \
                 --ram",
                self.wanted, self.held
            ),
        }
    }
}

/// What the server says when the RAM limit `ram` is less than what the engine
/// must hold to run at all. `needs` is that memory by what it is for:
/// the message names every share and the whole in bytes, the number that
/// `--ram` takes as it stands.
pub fn too_little_ram(ram: u64, needs: &[(&str, u64)]) -> String {
    let required: u64 = needs.iter().map(|(_, bytes)| bytes).sum();
    let shares: Vec<String> =
        needs.iter().map(|(what, bytes)| format!("{} for {what}", Bytes(*bytes))).collect();
    format!(
        "--ram {} is less than the {} the engine needs to run ({required} bytes): {}",
        Bytes(ram),
        Bytes(required),
        shares.join(", ")
    )
}

/// Parses a size on the command line: a number of bytes, or a number with a
/// binary unit (`512M`, `16G`, `1.5G`; K, M, G and T, upper or lower case,
/// with an optional `iB` or `B` after it).
pub fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim();
    let unit_at = text.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(text.len());
    let (number, unit) = text.split_at(unit_at);
    let scale: u64 = match unit.to_ascii_lowercase().trim_end_matches("ib").trim_end_matches('b') {
        "" => 1,
        "k" => 1 << 10,
        "m" => 1 << 20,
        "g" => 1 << 30,
        "t" => 1 << 40,
        _ => return None,
    };
    if number.is_empty() || number.starts_with('.') || number.ends_with('.') {
        return None;
    }
    let value: f64 = number.parse().ok()?;
    let bytes = value * scale as f64;
    (bytes.is_finite() && bytes < u64::MAX as f64).then_some(bytes as u64)
}

/// The most VRAM the engine may hold on each device (`--vram`): everything the
/// driver counts for the process there, its context and the kernels' code
/// too, for all loaded models together. A device with a cap keeps no reserve
/// for other programs: the operator decided what is left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramCap {
    /// The same cap on every device the engine uses (`--vram 10G`).
    Every(u64),
    /// A cap on each device named by the driver's ordinal (`--vram
    /// 0:10G,1:11G`); a device not named has none.
    Each(Vec<(u32, u64)>),
}

impl VramCap {
    /// Reads the value of `--vram`: one size, or `device:size` pairs
    /// separated by commas. `Err` says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        let size = |text: &str| -> Result<u64, String> {
            match parse_size(text) {
                Some(0) => Err("a cap of 0 bytes leaves the engine nothing".into()),
                Some(bytes) => Ok(bytes),
                None => Err(format!("'{}' is not a size such as 10G or 512M", text.trim())),
            }
        };
        if !text.contains(':') {
            return size(text).map(Self::Every);
        }
        let mut each: Vec<(u32, u64)> = Vec::new();
        for pair in text.split(',') {
            let (device, bytes) = pair
                .split_once(':')
                .ok_or_else(|| format!("'{}' is not device:size, such as 0:10G", pair.trim()))?;
            let device: u32 = device
                .trim()
                .parse()
                .map_err(|_| format!("'{}' is not a device number", device.trim()))?;
            if each.iter().any(|(known, _)| *known == device) {
                return Err(format!("device {device} is named twice"));
            }
            each.push((device, size(bytes)?));
        }
        Ok(Self::Each(each))
    }

    /// The cap of device `ordinal`.
    pub fn of(&self, ordinal: u32) -> Option<u64> {
        match self {
            Self::Every(bytes) => Some(*bytes),
            Self::Each(each) => each.iter().find(|(d, _)| *d == ordinal).map(|(_, bytes)| *bytes),
        }
    }

    /// Whether the cap fits the devices the driver reports (`ordinal`, the
    /// bytes it has) and the devices the models may use (`None`: all of them).
    /// A cap on a device that is not there or that no model uses does
    /// nothing, and one above what a device has cannot be: they are errors.
    /// A cap of all a device has is one: the device keeps no reserve.
    pub fn check(&self, devices: &[(u32, u64)], used: Option<&[u32]>) -> Result<(), String> {
        let named: Vec<u32> = match self {
            Self::Every(_) => {
                used.map_or_else(|| devices.iter().map(|d| d.0).collect(), <[u32]>::to_vec)
            }
            Self::Each(each) => each.iter().map(|(d, _)| *d).collect(),
        };
        for ordinal in named {
            let Some((_, total)) = devices.iter().find(|(d, _)| *d == ordinal) else {
                let known: Vec<String> = devices.iter().map(|d| d.0.to_string()).collect();
                return Err(format!(
                    "there is no device {ordinal}; the driver reports {}",
                    if known.is_empty() { "none".to_owned() } else { known.join(", ") }
                ));
            };
            if used.is_some_and(|used| !used.contains(&ordinal)) {
                return Err(format!("device {ordinal} is not one the engine uses (--devices)"));
            }
            let cap = self.of(ordinal).unwrap_or(0);
            if cap > *total {
                return Err(format!(
                    "{} for device {ordinal} is more than the {} it has ({total} bytes)",
                    Bytes(cap),
                    Bytes(*total)
                ));
            }
        }
        Ok(())
    }
}

/// Parses a K/V format name.
pub fn cache_format(name: &str) -> Option<CacheFormat> {
    CacheFormat::ALL.into_iter().find(|format| format_name(*format) == name)
}

/// The name of a K/V format on the command line and in the log.
pub fn format_name(format: CacheFormat) -> &'static str {
    match format {
        CacheFormat::F16 => "f16",
        CacheFormat::Q8 => "q8",
        CacheFormat::Q7 => "q7",
        CacheFormat::Q6 => "q6",
        CacheFormat::Q5 => "q5",
        CacheFormat::Q4 => "q4",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
    }

    #[test]
    fn sizes_are_numbers_with_a_binary_unit() {
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("4096"), Some(4096));
        assert_eq!(parse_size("512M"), Some(512 << 20));
        assert_eq!(parse_size("16G"), Some(16 << 30));
        assert_eq!(parse_size("16GiB"), Some(16 << 30));
        assert_eq!(parse_size("1.5g"), Some(3 << 29));
        assert_eq!(parse_size("2kB"), Some(2048));
        assert_eq!(parse_size(" 1T "), Some(1 << 40));
        for bad in ["", "G", "-1", "1.", ".5G", "1x", "1 000", "nan", "1GB2", "99999999999T"] {
            assert_eq!(parse_size(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_ram_limit_that_is_too_small_is_answered_with_every_share_and_the_whole_in_bytes() {
        let needs = [
            ("its step buffers", 3 << 20),
            ("the token embedding table and the rows of a step", 200 << 20),
        ];
        let said = too_little_ram(4 << 20, &needs);
        assert_eq!(
            said,
            "--ram 4.0 MiB is less than the 203.0 MiB the engine needs to run (212860928 bytes): \
             3.0 MiB for its step buffers, 200.0 MiB for the token embedding table and the rows \
             of a step"
        );
        // The number of bytes it names is a limit the option takes.
        assert_eq!(parse_size("212860928"), Some(203 << 20));
        assert_eq!(
            too_little_ram(0, &[("its step buffers", 1024)]),
            "--ram 0 B is less than the 1.0 KiB the engine needs to run (1024 bytes): 1.0 KiB \
             for its step buffers"
        );
    }

    #[test]
    fn devices_are_named_by_number_or_as_llama_cpp_names_them() {
        assert_eq!(device_names("1,0"), Ok((vec![1, 0], None)));
        assert_eq!(device_names("CUDA1, cuda0"), Ok((vec![1, 0], Some(Backend::Cuda))));
        assert_eq!(device_names("Vulkan0"), Ok((vec![0], Some(Backend::Vulkan))));
        assert_eq!(Backend::Vulkan.device_name(2), "Vulkan2");
        let two = device_names("CUDA0,Vulkan0").unwrap_err();
        assert!(two.contains("two backends"), "{two}");
        let mixed = device_names("CUDA0,1").unwrap_err();
        assert!(mixed.contains("mixes names"), "{mixed}");
        for bad in ["", "gpu0", "CUDA", "CUDA-1", "0,,1"] {
            assert!(device_names(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn shares_follow_the_reported_bandwidth() {
        assert!(close(&shares_by_bandwidth(&[3.0, 1.0]), &[0.75, 0.25]));
        assert!(close(&shares_by_bandwidth(&[5.0]), &[1.0]));
        // Nothing reported: equal shares. One device silent: the mean of the others.
        assert!(close(&shares_by_bandwidth(&[0.0, 0.0]), &[0.5, 0.5]));
        assert!(close(&shares_by_bandwidth(&[4.0, 0.0, 2.0]), &[4.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0]));
        assert!(close(&shares_by_bandwidth(&[f64::NAN, 2.0]), &[0.5, 0.5]));
    }

    #[test]
    fn pages_are_bound_by_the_fullest_device() {
        let big =
            Room { usable: 1000, fixed: 100, per_sequence: 50, per_page: 10, largest_buffer: !0 };
        let small = Room { usable: 500, ..big };
        assert_eq!(pages_that_fit(&[big], 2), 80);
        assert_eq!(pages_that_fit(&[big, small], 2), 30);
        assert_eq!(pages_that_fit(&[big, small], 4), 20);
        // A device that cannot hold the model holds no page.
        assert_eq!(pages_that_fit(&[big, Room { usable: 120, ..small }], 1), 0);
        // A device without attention blocks does not bound the pool.
        assert_eq!(pages_that_fit(&[big, Room { per_page: 0, ..small }], 2), 80);
        assert_eq!(pages_that_fit(&[], 1), 0);
    }

    /// Review 1 of #257: the pool's pages are one buffer of each device, so a device whose
    /// largest buffer is below the room left for them (Mesa's Intel driver: 4 GiB, on an iGPU
    /// with some 45 GiB free) bounds the pool by that buffer, where the load failed at the
    /// allocation before.
    #[test]
    fn pages_are_bound_by_the_largest_buffer_of_a_device() {
        let gib = 1u64 << 30;
        let igpu = Room {
            usable: 45 * gib,
            fixed: 7 * gib,
            per_sequence: gib / 8,
            per_page: 30 << 20,
            largest_buffer: 4 * gib,
        };
        let pages = pages_that_fit(&[igpu], 2);
        assert_eq!(pages, (4 * gib / (30 << 20)) as u32);
        assert!(u64::from(pages) * igpu.per_page <= igpu.largest_buffer);
        // Without the limit the room alone bounds it.
        let unbounded = Room { largest_buffer: u64::MAX, ..igpu };
        assert_eq!(pages_that_fit(&[unbounded], 2), ((38 * gib - gib / 4) / (30 << 20)) as u32);
    }

    #[test]
    fn a_pool_holds_what_it_was_sized_for() {
        for (tokens, parallel) in [(1, 1), (128, 1), (129, 2), (4096, 2), (100_000, 4)] {
            let pages = pool_pages(tokens, parallel);
            assert!(pool_tokens(pages, parallel) >= tokens, "{tokens} tokens, {parallel}");
            assert!(pool_tokens(pages - 1, parallel) < tokens + CELLS_PER_PAGE);
        }
        assert_eq!(pool_tokens(1, 2), 0);
    }

    #[test]
    fn the_default_context_is_the_models_own_or_what_of_it_fits() {
        let plan = |pages| ContextPlan::new(None, 262_144, pages, 2, None);
        // 700 pages for two sequences: 698 * 128 = 89344 tokens, rounded down,
        // of the model's 262144.
        assert_eq!(
            plan(700),
            ContextPlan {
                wanted: 262_144,
                held: 89_088,
                asked: false,
                ram: None,
                bound: Bound::Vram
            }
        );
        assert!(plan(700).why().contains("262144 tokens and the devices' VRAM holds 89088"));
        // Room for more than the model's own context: the model's own, all in VRAM.
        assert_eq!(plan(10_000).context(), 262_144);
        assert_eq!(plan(2050).context(), 262_144);
        assert_eq!(plan(2049).context(), 261_120);
        // Too little to round.
        assert_eq!(plan(10).context(), 1024);
        assert_eq!(plan(5).context(), 384);
        assert_eq!(plan(1).context(), 0);
        // A context that was asked for is what was asked, whatever fits.
        let asked = ContextPlan::new(Some(500_000), 262_144, 10, 2, None);
        assert_eq!(
            (asked.wanted, asked.held, asked.why().as_str()),
            (500_000, 500_000, "as asked")
        );
    }

    #[test]
    fn a_mixtures_k_and_v_lie_in_ram_and_its_keys_in_vram() {
        let (gib, mib) = (1u64 << 30, 1u64 << 20);
        // Flash-Next's pages: 1.67 MB of K and V and 0.19 MB of keys.
        let parts = [(1_671_168, 196_608)];
        // RAM enough for the K and V of any context here.
        let plenty = Some(KvRam::new((64 * gib + RUN_RAM, true), 0, (0, 0), parts[0].0));
        // A card with 10 GiB for slots and a floor of 1 GiB holds the keys of
        // the model's own context in half of the 9 GiB above the floor, and of
        // twice as many pages for a context that was named.
        let own = key_pages(&[10 * gib], &[gib], &parts, KEYS_SHARE);
        assert_eq!(own, (9 * gib / 2 / 196_608) as u32);
        assert_eq!(key_pages(&[10 * gib], &[gib], &parts, 1), 2 * own);
        let plan = ContextPlan::new(None, 262_144, own, 1, plenty);
        assert_eq!(plan.context(), 262_144);
        assert!(plan.why().starts_with("the model's own context; K and V in page-locked RAM"));
        // A small card: the keys of the model's own context do not fit in half of
        // what is above the floor, so the context is what does, in whole thousands.
        let small = key_pages(&[gib], &[600 * mib], &parts, KEYS_SHARE);
        let plan = ContextPlan::new(None, 262_144, small, 4, plenty);
        assert_eq!(plan.context(), pool_tokens(small, 4) / 1024 * 1024);
        assert!(plan.context() < 262_144 && plan.context() > 100_000, "{plan:?}");
        assert!(plan.why().contains("--context"), "{}", plan.why());
        // A context that was asked for, larger than the model's own as a total of
        // four sequences of 128k cells each, is what was asked.
        let asked = ContextPlan::new(Some(524_288), 262_144, own, 4, plenty);
        assert!(asked.asked && asked.context() == 524_288, "{asked:?}");
        // Of the model's own context the devices must hold the least a model is
        // served with; a context that was named may be smaller than that (a
        // small machine leaves its RAM to the experts) and is what was asked.
        let holding = |tokens| pool_pages(tokens, 1);
        assert_eq!(plan.too_short(), None);
        assert_eq!(ContextPlan::new(None, 262_144, holding(8192), 1, plenty).too_short(), None);
        assert_eq!(
            ContextPlan::new(None, 262_144, holding(4096), 1, plenty).too_short(),
            Some(SINGLE_DEVICE_MIN_CONTEXT)
        );
        assert_eq!(ContextPlan::new(None, 4096, holding(4096), 1, plenty).too_short(), None);
        assert_eq!(ContextPlan::new(None, 4096, holding(2048), 1, plenty).too_short(), Some(4096));
        for small in [2048, 4096] {
            let named = ContextPlan::new(Some(small), 262_144, holding(small), 1, plenty);
            assert_eq!((named.context(), named.too_short()), (small, None));
        }
        assert!(asked.why().starts_with("as asked; K and V in page-locked RAM"), "{}", asked.why());
        // A worker without attention layers holds no keys.
        assert_eq!(
            key_pages(&[10 * gib, 10 * gib], &[gib, gib], &[parts[0], (0, 0)], KEYS_SHARE),
            own
        );
        // No room above the floor: no keys.
        assert_eq!(key_pages(&[gib], &[2 * gib], &parts, 1), 0);
    }

    /// The context follows the RAM (the owner, 2026-12-06): without `--context` the K and V of
    /// the model's own context take what the tier of experts leaves of the free RAM, at least
    /// half of it; a dense model has no tier and gives them all. A named context that takes more
    /// loads with a warning that says what is left, and is refused only where RAM cannot hold
    /// its K and V at all.
    #[test]
    fn the_context_follows_the_ram() {
        let (gib, mib) = (1u64 << 30, 1u64 << 20);
        // The 35B: 1.33 MiB of K and V a page in RAM (the MTP block's with the model's), 2.66 GiB
        // for a context of 262144 tokens (a model whose own is that); its experts without a VRAM
        // slot take 12 GiB.
        let per_page = 1_392_640;
        let ram =
            |free, tier| Some(KvRam { free, named: true, tier, tier_floor: 0, per_page, near: 1 });
        let own = |ram| ContextPlan::new(None, 262_144, u32::MAX, 1, ram);
        // `--ram 8G`: the tier wants more than the 7.8 GiB that are free, so K and V get half,
        // 3.9 GiB, which holds the model's own context.
        let eight = own(ram(8 * gib - 200 * mib, 12 * gib));
        assert_eq!(eight.context(), 262_144);
        assert!(eight.ram_verdict(1).unwrap().unwrap().within);
        // `--ram 4G`: half of 3.8 GiB holds about 187k tokens, rounded down to thousands.
        let free = 4 * gib - 200 * mib;
        let four = own(ram(free, 12 * gib));
        let fits = pool_tokens(ram(free, 0).unwrap().pages_in(free / 2), 1);
        assert_eq!(four.context(), fits / 1024 * 1024);
        assert!((150_000..200_000).contains(&four.context()), "{four:?}");
        assert_eq!(four.bound, Bound::Ram);
        assert!(four.why().contains("the RAM holds the K and V of"), "{}", four.why());
        assert!(four.why().contains("half of the"), "{}", four.why());
        // A tier that wants little leaves K and V more than half: 1 GiB of 3 for the tier.
        let little = own(ram(3 * gib, gib)).context();
        assert!(little > own(ram(3 * gib, 12 * gib)).context(), "{little}");
        // A dense model (no tier) gives K and V all of it.
        let dense = ram(2 * gib, 0).unwrap();
        assert_eq!(dense.share(), 2 * gib);
        assert!(own(Some(dense)).why().contains("all of the"));
        // The keys in VRAM still bound it where they hold less.
        let keys = ContextPlan::new(None, 262_144, 300, 1, ram(64 * gib, 0));
        assert_eq!((keys.context(), keys.bound), (pool_tokens(300, 1) / 1024 * 1024, Bound::Vram));
        // A named context above the share loads, and the warning says what is left.
        let named = ContextPlan::new(Some(262_144), 262_144, u32::MAX, 1, ram(3 * gib, 12 * gib));
        let verdict = named.ram_verdict(1).unwrap().unwrap();
        assert!(!verdict.within);
        assert!(
            verdict.said.contains("which leaves") && verdict.said.contains("tier of experts"),
            "{}",
            verdict.said
        );
        // One whose K and V the RAM cannot hold at all is refused.
        let too_much = ContextPlan::new(Some(262_144), 262_144, u32::MAX, 1, ram(gib, 0));
        let refused = too_much.ram_verdict(1).unwrap().unwrap_err();
        assert!(refused.contains("take up to"), "{refused}");
        // The tier of experts keeps its floor: a named context whose K and V would take it is
        // refused, not loaded to end with a 507 when a request reaches it (review 1 of the memory
        // plan: 48.6 MiB on the 35B).
        let pages = pool_pages(262_144, 1);
        let bytes = ram(gib, 0).unwrap().bytes(pages);
        let floored = |floor| {
            let ram =
                KvRam::new((bytes + RUN_RAM + 20 * mib, true), 0, (12 * gib, floor), per_page);
            ContextPlan::new(Some(262_144), 262_144, u32::MAX, 1, Some(ram)).ram_verdict(1).unwrap()
        };
        assert!(floored(10 * mib).is_ok());
        let refused = floored(48 * mib).unwrap_err();
        assert!(refused.contains("keeps 48.0 MiB"), "{refused}");
        // A model whose state is all in VRAM has no verdict.
        assert_eq!(ContextPlan::new(Some(4096), 4096, 100, 1, None).ram_verdict(1), None);
    }

    /// The near pages of K and V follow what the devices measured (#195 option (b)): a page in
    /// VRAM pays at the contexts where what a decode row saves reading it from VRAM beats the
    /// misses its VRAM as expert slots would spare; none but page 0 where it never does; all a
    /// model without experts has room for.
    #[test]
    fn the_near_pages_are_as_many_as_pay_by_what_was_measured() {
        let mib = 1u64 << 20;
        // The 35B on one card (10 attention layers, 1.33 MiB of K and V a page, experts of
        // 1.66 MiB, 8 of 256 picked a row): 41 ns a cell and layer from RAM, 75 us an upload.
        let card = NearPrice {
            far_cell: 41e-9,
            layers: 10,
            page_bytes: 1_392_640,
            expert_bytes: 1_740_000,
            miss: 75e-6,
            free_pages: 0,
        };
        let share = 8.0 / 256.0;
        let plan = near_pages(&[card], 2051, share, 10_000);
        let (cost, gain) = (128.0 * 41e-9 * 10.0, 1_392_640.0 / 1_740_000.0 * share * 75e-6);
        assert!((plan.cost - cost).abs() < 1e-12 && (plan.gain - gain).abs() < 1e-12, "{plan:?}");
        let pays_to = (2051.0 * cost / gain) as u64;
        assert_eq!(plan.pays_to, Some(pays_to));
        assert_eq!(plan.pages, (pays_to / u64::from(CELLS_PER_PAGE)) as u32);
        assert!((300..600).contains(&plan.pages), "{plan:?}");
        // Room for fewer: as many as there is room for.
        assert_eq!(near_pages(&[card], 2051, share, 100).pages, 100);
        // A link that reads a cell as fast as VRAM and uploads slowly: no page beyond page 0.
        let fast = NearPrice { far_cell: 0.5e-9, miss: 400e-6, ..card };
        let none = near_pages(&[fast], 2051, share, 10_000);
        assert_eq!((none.pages, none.pays_to), (1, Some(0)), "{none:?}");
        // Two cards that share the layers: the costs and gains of both count.
        let half = NearPrice { layers: 5, page_bytes: card.page_bytes / 2, ..card };
        let both = near_pages(&[half, half], 2051, share, 10_000);
        assert!((both.cost - plan.cost).abs() < 1e-12, "{both:?}");
        assert!((both.gain - plan.gain).abs() < 1e-12, "{both:?}");
        // A model without experts gains nothing from the VRAM: every page it has room for.
        let dense = NearPrice { expert_bytes: 0, ..card };
        let all = near_pages(&[dense], 2051, 0.0, 777);
        assert_eq!((all.pages, all.pays_to), (777, None));
        // No room at all: page 0, which the page tables need.
        assert_eq!(near_pages(&[card], 2051, share, 0).pages, 1);
        // Slots that hold every expert beside the first 900 pages gain nothing from their
        // VRAM: those stay near whatever a page costs; where the link is fast, no more.
        let roomy = NearPrice { free_pages: 900, ..card };
        assert_eq!(near_pages(&[roomy], 2051, share, 10_000).pages, 900);
        assert_eq!(near_pages(&[roomy], 2051, share, 500).pages, 500);
        let fast_roomy = NearPrice { free_pages: 900, ..fast };
        let free = near_pages(&[fast_roomy], 2051, share, 10_000);
        assert_eq!((free.pages, free.free, free.pays_to), (900, 900, Some(0)), "{free:?}");
        // Beyond them the price rules again: as many as pay, never fewer than are free.
        let few = NearPrice { free_pages: 10, ..card };
        assert_eq!(near_pages(&[few], 2051, share, 10_000).pages, plan.pages);
        // Of two cards, one whose slots hold every expert gains nothing from its first pages;
        // the other's gain counts alone there.
        let both_free =
            near_pages(&[half, NearPrice { free_pages: 10_000, ..half }], 2051, share, 10_000);
        assert!(both_free.pages > both.pages, "{both_free:?} {both:?}");
        // The RAM the K and V of a pool take counts the pages that stay near.
        let ram = KvRam::new((8 << 30, true), 0, (0, 0), card.page_bytes).with_near(plan.pages);
        assert_eq!(ram.bytes(plan.pages + 10), 10 * card.page_bytes);
        assert_eq!(ram.pages_in(10 * card.page_bytes), plan.pages + 10);
        assert!(ram.free > 7 * 1024 * mib);
    }

    /// A miss of the slots costs what serves it (review 1 of the near pages): an upload where
    /// the tier of experts in RAM holds all it wants, a read from the drive besides for the
    /// experts it cannot hold. Where the RAM is short a slot spares more, and fewer pages stay
    /// near (the 35B on the RTX 4070 at `--ram 8G`, with most experts on the drive).
    #[test]
    fn a_tier_short_of_ram_prices_a_miss_as_a_read_from_the_drive_and_keeps_fewer_pages_near() {
        let gib = 1u64 << 30;
        let expert = 2u64 << 20;
        // A drive at 3 GB/s: 0.7 ms an expert of 2 MiB, against 85 us an upload.
        let drive = Some(3e9);
        assert_eq!(miss_price(85e-6, expert, 1.0, drive), 85e-6);
        let all_out = miss_price(85e-6, expert, 0.0, drive);
        assert!((all_out - (85e-6 + expert as f64 / 3e9)).abs() < 1e-12, "{all_out}");
        let third = miss_price(85e-6, expert, 0.3, drive);
        assert!((third - (85e-6 + 0.7 * expert as f64 / 3e9)).abs() < 1e-12, "{third}");
        // Not measured: the upload alone.
        assert_eq!(miss_price(85e-6, expert, 0.3, None), 85e-6);
        // What the tier holds: all it wants where the RAM leaves it that, less where the K and
        // V of the pool take the rest, at least its floor.
        let ram = KvRam::new((10 * gib, true), 0, (6 * gib, gib), 128 << 20);
        assert_eq!(ram.tier_held(1), 1.0);
        let short = KvRam::new((4 * gib, true), 0, (12 * gib, gib), 128 << 20);
        let held = short.tier_held(9);
        let free = short.free - 8 * (128 << 20);
        assert!((held - free as f64 / (12 * gib) as f64).abs() < 1e-12, "{held}");
        assert_eq!(short.tier_held(1_000_000), 1.0 / 12.0, "the tier's floor stays");
        assert_eq!(KvRam::new((4 * gib, true), 0, (0, 0), 1).tier_held(9), 1.0);
        // The 35B on one card: a miss at an upload keeps hundreds of pages near; with 70 % of
        // the experts on the drive (#194) a slot spares about six times as much, and the pages
        // near are as many times fewer.
        let card = |miss| NearPrice {
            far_cell: 70e-9,
            layers: 10,
            page_bytes: 1_392_640,
            expert_bytes: expert,
            miss,
            free_pages: 0,
        };
        let share = 8.0 / 256.0;
        let ample = near_pages(&[card(miss_price(85e-6, expert, 1.0, drive))], 2051, share, 4096);
        let starved = near_pages(&[card(miss_price(85e-6, expert, 0.3, drive))], 2051, share, 4096);
        assert!(ample.pages > 500, "{ample:?}");
        assert!(starved.pages * 4 < ample.pages, "{starved:?} {ample:?}");
        assert!(starved.gain > 4.0 * ample.gain, "{starved:?} {ample:?}");
    }

    /// The near pages never make the context the indexer's keys fit shorter than page 0 alone
    /// does (review 1 of the near pages): they take half of what is left once the keys of the
    /// context wanted have their room at the share they are fitted with.
    #[test]
    fn the_near_pages_leave_the_keys_of_the_context_wanted_their_room() {
        let mib = 1u64 << 20;
        // The 35B on one card: 1.33 MiB of K and V and 0.156 MiB of keys a page, 717 MiB for
        // the slots' floor, 8 193 pages for its own 1M tokens.
        let (kv, keys) = (1_392_640u64, 163_840u64);
        let parts = [(kv, keys)];
        let floor = [717 * mib];
        let wanted = 8193u32;
        let need = keys * u64::from(wanted);
        for room_above in [2 * need, 5 * need / 2, 3 * need, 7 * need / 2, 4 * need, 8 * need] {
            let room = [floor[0] + room_above];
            for share in [1, KEYS_SHARE] {
                let most = near_room(&room, &floor, &parts, wanted, share);
                let alone = key_pages(&room, &[floor[0] + kv], &parts, share).min(wanted);
                let near = key_pages(&room, &[floor[0] + kv * u64::from(most)], &parts, share);
                assert!(near.min(wanted) >= alone, "{room_above} {share}: {most} {near} {alone}");
            }
        }
        // At 2.5 times the keys above the floor the model's own context takes twice its keys'
        // bytes, and the near pages half of the rest (the review's case: 520 pages, counted
        // beside the keys at a share of 1, cut it to 807 296 tokens; now 241, and the context
        // is all of it); a named one, whose keys may take all of the room, leaves them more.
        // At twice the keys, nothing is left: page 0 alone.
        let room = [floor[0] + 5 * need / 2];
        let own = near_room(&room, &floor, &parts, wanted, KEYS_SHARE);
        assert_eq!(own, 1 + ((5 * need / 2 - kv - 2 * need) / NEAR_SHARE / kv) as u32);
        assert_eq!(own, 241);
        let near = [floor[0] + kv * u64::from(own)];
        assert!(key_pages(&room, &near, &parts, KEYS_SHARE) >= wanted);
        let named = near_room(&room, &floor, &parts, wanted, 1);
        assert_eq!(named, 1 + ((5 * need / 2 - kv - need) / NEAR_SHARE / kv) as u32);
        assert_eq!(near_room(&[floor[0] + 2 * need], &floor, &parts, wanted, KEYS_SHARE), 1);
        // Room for more than the pool: the pool's pages.
        assert_eq!(near_room(&[64 << 30], &floor, &parts, 100, KEYS_SHARE), 100);
        // A device without attention layers does not count.
        assert_eq!(near_room(&[64 << 30, 0], &[0, 0], &[parts[0], (0, 0)], 100, 2), 100);
        // No device with attention layers: page 0.
        assert_eq!(near_room(&[64 << 30], &[0], &[(0, 0)], 100, 2), 1);
    }

    #[test]
    fn the_attention_kind_is_read_from_the_metadata() {
        assert!(AttentionKind::Indexed.kv_in_ram());
        assert!(!AttentionKind::Full.kv_in_ram());
        assert_eq!(AttentionKind::Indexed.near_pages(1, 2049), Some(1));
        assert_eq!(AttentionKind::Indexed.near_pages(0, 2049), Some(1));
        assert_eq!(AttentionKind::Indexed.near_pages(300, 2049), Some(300));
        assert_eq!(AttentionKind::Indexed.near_pages(3000, 2049), None);
        assert_eq!(AttentionKind::Indexed.near_pages(1, 1), None);
        assert_eq!(AttentionKind::Full.near_pages(1, 2049), None);
    }

    #[test]
    fn a_vram_cap_is_one_size_or_a_size_per_device() {
        let gib = 1u64 << 30;
        assert_eq!(VramCap::parse("10G"), Ok(VramCap::Every(10 * gib)));
        assert_eq!(
            VramCap::parse("0:10G,1:11G"),
            Ok(VramCap::Each(vec![(0, 10 * gib), (1, 11 * gib)]))
        );
        assert_eq!(VramCap::parse(" 1 : 512M "), Ok(VramCap::Each(vec![(1, 512 << 20)])));
        assert_eq!(VramCap::parse("0:10G").unwrap().of(1), None);
        assert_eq!(VramCap::parse("10G").unwrap().of(7), Some(10 * gib));
        for (bad, why) in [
            ("", "is not a size"),
            ("lots", "is not a size"),
            ("0", "leaves the engine nothing"),
            ("1:0", "leaves the engine nothing"),
            ("0:10G,0:11G", "device 0 is named twice"),
            ("x:10G", "'x' is not a device number"),
            ("0:10G,11G", "'11G' is not device:size"),
            ("0:", "is not a size"),
            ("-1:4G", "is not a device number"),
        ] {
            let said = VramCap::parse(bad).expect_err(bad);
            assert!(said.contains(why), "{bad:?}: {said}");
        }
    }

    #[test]
    fn a_vram_cap_must_hold_something_back_on_a_device_the_engine_uses() {
        let gib = 1u64 << 30;
        let cards = [(0, 12 * gib), (1, 12 * gib)];
        assert_eq!(VramCap::Every(10 * gib).check(&cards, None), Ok(()));
        assert_eq!(VramCap::Every(12 * gib).check(&cards, None), Ok(()));
        let said = VramCap::Every(13 * gib).check(&cards, None).unwrap_err();
        assert_eq!(
            said,
            "13.00 GiB for device 0 is more than the 12.00 GiB it has (12884901888 bytes)"
        );
        let each = VramCap::Each(vec![(1, 8 * gib)]);
        assert_eq!(each.check(&cards, None), Ok(()));
        assert_eq!(each.check(&cards, Some(&[0, 1])), Ok(()));
        let said = each.check(&cards, Some(&[0])).unwrap_err();
        assert_eq!(said, "device 1 is not one the engine uses (--devices)");
        let said = VramCap::Each(vec![(2, gib)]).check(&cards, None).unwrap_err();
        assert_eq!(said, "there is no device 2; the driver reports 0, 1");
        // One size for every device holds for the devices that are used.
        assert_eq!(VramCap::Every(gib).check(&cards, Some(&[1])), Ok(()));
    }

    /// A plan under a cap is the plan of devices that have what the cap leaves: the pages of
    /// context follow the fullest device, and the shares of a split leave the capped device
    /// no more than it holds.
    #[test]
    fn a_plan_under_a_cap_keeps_to_what_the_cap_leaves_on_every_device() {
        use ares_cuda::vram::{VramLimit, room_under};
        let (gib, mib) = (1u64 << 30, 1u64 << 20);
        let headroom = 256 * mib;
        // Two cards with 11.5 GiB free; the process holds 150 MiB on each (its contexts).
        let free = 11 * gib + 512 * mib;
        let own = Some(150 * mib);
        let room = |limit| room_under(free, limit, own).unwrap();
        assert_eq!(room(None), free);
        let capped = room(Some(VramLimit::Cap(9 * gib)));
        assert_eq!(capped, 9 * gib - 150 * mib);
        // The 27B's shape on two cards: weights and step 6 GiB and 4 GiB, 30 MiB a page.
        let rooms = |usable: [u64; 2]| {
            [(usable[0], 6 * gib), (usable[1], 4 * gib)].map(|(usable, fixed)| Room {
                usable: usable - headroom,
                fixed,
                per_sequence: 150 * mib,
                per_page: 30 * mib,
                largest_buffer: u64::MAX,
            })
        };
        let all = pages_that_fit(&rooms([free, free]), 2);
        let under = pages_that_fit(&rooms([capped, free]), 2);
        assert!(under < all, "{under} of {all}");
        // What the pages take on the capped card fits what the cap leaves.
        let taken = 6 * gib + 2 * 150 * mib + u64::from(under) * 30 * mib + headroom;
        assert!(taken <= capped && capped - taken < 30 * mib, "{taken} of {capped}");
        // A reserve of a display comes off what is free the same way.
        assert_eq!(room(Some(VramLimit::Reserve(768 * mib))), free - 768 * mib);
        // Shares by bandwidth (0.6 / 0.4 of 16 GiB of weights) are lowered where the cap leaves
        // a device less than its share.
        let wanted = [0.6, 0.4];
        let most = [(capped - headroom) as f64 / (16 * gib) as f64, 1.0];
        let shares = ares_model::qwen35::device::fit_shares(&wanted, &most).unwrap();
        assert!(shares[0] < 0.6 && (shares[0] - most[0]).abs() < 1e-9, "{shares:?}");
        assert!((shares[0] + shares[1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn format_names_go_both_ways() {
        for format in CacheFormat::ALL {
            assert_eq!(cache_format(format_name(format)), Some(format));
        }
        assert_eq!(cache_format("q3"), None);
        assert_eq!(cache_format("Q8"), None);
    }
}
