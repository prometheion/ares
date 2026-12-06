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
    /// The devices to use, by the driver's index (CUDA's, or the Vulkan loader's).
    pub devices: Option<Vec<u32>>,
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
}

/// The pages of sequence state that fit on every device next to the model
/// and the state of `parallel` sequences. 0 when a device cannot even hold
/// the model.
pub fn pages_that_fit(rooms: &[Room], parallel: u32) -> u32 {
    rooms
        .iter()
        .map(|room| {
            let taken = room.fixed + room.per_sequence * u64::from(parallel);
            match (room.usable.checked_sub(taken), room.per_page) {
                (None, _) => 0,
                // A device without attention blocks holds no pages.
                (Some(_), 0) => u32::MAX,
                (Some(left), per_page) => u32::try_from(left / per_page).unwrap_or(u32::MAX),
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

/// The pages of a mixture of experts' pools whose K and V lie in VRAM: page 0
/// alone, which the devices' page tables name before a driver writes them
/// (`ares_model::qwen4exp::device::Options::near_pages`). The K and V of every
/// other page lie in page-locked RAM as the sequences grow into them
/// (`ares_model::blocks::far`): the attention reads only the cells its indexer
/// picks, the same bytes a step whatever the context, so K and V in RAM cost a
/// step little, and the VRAM they took is expert slots (the owner's design of
/// 2026-12-06). The indexer's keys of every page stay in VRAM: the block scores
/// read all of them.
pub const NEAR_PAGES: u32 = 1;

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

/// The context a model is served with: what was wanted and how much of it
/// the devices hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextPlan {
    /// The tokens of state for all sequences together that were wanted: the
    /// operator's `--context`, or the model's own context (its file's context
    /// length, the owner's rule of 2026-11-22) when none was named.
    pub wanted: u32,
    /// The tokens the pools are made for: what was wanted, or of the model's
    /// own context what the devices hold when it does not fit (a context that
    /// was asked for and does not fit is refused).
    pub held: u32,
    /// Whether the operator named the context.
    pub asked: bool,
    /// Whether the K and V lie in RAM and only the indexer's keys in VRAM
    /// (a mixture of experts, [`NEAR_PAGES`]), or all of the state in VRAM.
    pub in_ram: bool,
}

impl ContextPlan {
    /// The plan for `asked` tokens (`None`: the model's own context,
    /// `model_context`) when `pages_fit` pages fit on the devices beside the
    /// model with `parallel` sequences: in VRAM, or for a model whose K and V
    /// lie in RAM (`in_ram`) the pages whose indexer keys fit there. A context
    /// that was asked for is what was asked: one that does not fit is refused
    /// as it was asked. What fits of the model's own is rounded down to whole
    /// thousands of tokens (1024) when it is not all of it, so that the
    /// estimate behind it has a little slack.
    pub fn new(
        asked: Option<u32>,
        model_context: u32,
        pages_fit: u32,
        parallel: u32,
        in_ram: bool,
    ) -> Self {
        match asked {
            Some(context) => Self { wanted: context, held: context, asked: true, in_ram },
            None => {
                let fits = pool_tokens(pages_fit, parallel);
                let held = if fits >= model_context {
                    model_context
                } else if fits >= 2048 {
                    fits / 1024 * 1024
                } else {
                    fits
                };
                Self { wanted: model_context, held, asked: false, in_ram }
            }
        }
    }

    /// The tokens the pool is made for.
    pub fn context(&self) -> u32 {
        self.held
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
        match (self.asked, self.held == self.wanted, self.in_ram) {
            (true, _, false) => "as asked".into(),
            (true, _, true) => format!("as asked; {RAM}"),
            (false, true, false) => "the model's own context, all of it in VRAM".into(),
            (false, true, true) => format!("the model's own context; {RAM}"),
            (false, false, false) => format!(
                "the model's own context is {} tokens and the devices' VRAM holds {} of them; \
                 this model's K and V do not move to RAM, so the context is what VRAM holds",
                self.wanted, self.held
            ),
            (false, false, true) => format!(
                "the model's own context is {} tokens, and the indexer's keys of {} of them \
                 fit in VRAM beside the experts' slots (at most half of the room above the \
                 slots' floor); {RAM}; name a context with --context to take more",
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
        let big = Room { usable: 1000, fixed: 100, per_sequence: 50, per_page: 10 };
        let small = Room { usable: 500, fixed: 100, per_sequence: 50, per_page: 10 };
        assert_eq!(pages_that_fit(&[big], 2), 80);
        assert_eq!(pages_that_fit(&[big, small], 2), 30);
        assert_eq!(pages_that_fit(&[big, small], 4), 20);
        // A device that cannot hold the model holds no page.
        assert_eq!(pages_that_fit(&[big, Room { usable: 120, ..small }], 1), 0);
        // A device without attention blocks does not bound the pool.
        assert_eq!(pages_that_fit(&[big, Room { per_page: 0, ..small }], 2), 80);
        assert_eq!(pages_that_fit(&[], 1), 0);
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
        let plan = |pages| ContextPlan::new(None, 262_144, pages, 2, false);
        // 700 pages for two sequences: 698 * 128 = 89344 tokens, rounded down,
        // of the model's 262144.
        assert_eq!(
            plan(700),
            ContextPlan { wanted: 262_144, held: 89_088, asked: false, in_ram: false }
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
        let asked = ContextPlan::new(Some(500_000), 262_144, 10, 2, false);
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
        // A card with 10 GiB for slots and a floor of 1 GiB holds the keys of
        // the model's own context in half of the 9 GiB above the floor, and of
        // twice as many pages for a context that was named.
        let own = key_pages(&[10 * gib], &[gib], &parts, KEYS_SHARE);
        assert_eq!(own, (9 * gib / 2 / 196_608) as u32);
        assert_eq!(key_pages(&[10 * gib], &[gib], &parts, 1), 2 * own);
        let plan = ContextPlan::new(None, 262_144, own, 1, true);
        assert_eq!(plan.context(), 262_144);
        assert!(plan.why().starts_with("the model's own context; K and V in page-locked RAM"));
        // A small card: the keys of the model's own context do not fit in half of
        // what is above the floor, so the context is what does, in whole thousands.
        let small = key_pages(&[gib], &[600 * mib], &parts, KEYS_SHARE);
        let plan = ContextPlan::new(None, 262_144, small, 4, true);
        assert_eq!(plan.context(), pool_tokens(small, 4) / 1024 * 1024);
        assert!(plan.context() < 262_144 && plan.context() > 100_000, "{plan:?}");
        assert!(plan.why().contains("--context"), "{}", plan.why());
        // A context that was asked for, larger than the model's own as a total of
        // four sequences of 128k cells each, is what was asked.
        let asked = ContextPlan::new(Some(524_288), 262_144, own, 4, true);
        assert!(asked.asked && asked.context() == 524_288, "{asked:?}");
        // Of the model's own context the devices must hold the least a model is
        // served with; a context that was named may be smaller than that (a
        // small machine leaves its RAM to the experts) and is what was asked.
        let holding = |tokens| pool_pages(tokens, 1);
        assert_eq!(plan.too_short(), None);
        assert_eq!(ContextPlan::new(None, 262_144, holding(8192), 1, true).too_short(), None);
        assert_eq!(
            ContextPlan::new(None, 262_144, holding(4096), 1, true).too_short(),
            Some(SINGLE_DEVICE_MIN_CONTEXT)
        );
        assert_eq!(ContextPlan::new(None, 4096, holding(4096), 1, true).too_short(), None);
        assert_eq!(ContextPlan::new(None, 4096, holding(2048), 1, true).too_short(), Some(4096));
        for small in [2048, 4096] {
            let named = ContextPlan::new(Some(small), 262_144, holding(small), 1, true);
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
