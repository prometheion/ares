//! What each quant of a model by name would mean on this machine, and which one Ares recommends.
//!
//! The planner of the loader is asked, over the headers the source table knows and over what the
//! driver and NVML report of the devices (`Machine`): no file is there yet, no device is opened and
//! nothing is measured. So the answer is a load's own decision, less what a load measures.
//!
//! - **A dense model** lives wholly on the devices. The recommended quant is the largest at the
//!   first of the `RUNGS` that any quant meets: first enough bits and a long context, then less,
//!   never less context than the last rung (a quant that fits only with a few tokens of context is
//!   not named).
//! - **A mixture of experts** keeps its experts in VRAM, in RAM and on the drive. The recommended
//!   quant is the largest of which VRAM and RAM hold `HELD` beside the K and V of the context its
//!   plan gives (the context follows the RAM); the hot experts are there, and what is left on the
//!   drive is seldom picked. On a drive that turns or is slow all of it has to be held.
//!
//! For both, no quant above the 8-bit ones is named (`ABOVE_Q8`), and none is capped by its bits
//! below them (the owner's decision on #187, 2026-12-06).
//!
//! Where the header of a model is hollow, a load of it is refused (`crate::load`): it is planned
//! with, never served.
//!
//! The numbers of the rules are judgement, not measurement (`docs/dev/architecture/models-by-name.md`).

use std::path::Path;

use ares_core::units::{Bytes, GIB, MIB};
use ares_gguf::Gguf;
use ares_hub::{Named, Quant};
use serde::Serialize;

use crate::load::{DeviceFacts, LoadError, outlook, refuse};
use crate::plan::{Backend, Drafter, LoadOptions, SplitKind};

/// The rungs of a dense model, from the best: at least so many bits a weight, with room for at least
/// so much context of all sequences together. 131072 is the long context the rungs ask for (Muse
/// Glimmer's default context is 262144, but the outlook's context is the smaller of what fits and
/// the wish); a quant that holds less than 65536 is not named (the owner, 2026-12-06: a realistic
/// K and V, not a context on paper).
const RUNGS: &[(f64, u32)] = &[(4.0, 131_072), (4.0, USEFUL_CONTEXT), (0.0, USEFUL_CONTEXT)];

/// The least context a model is of use with: no quant is named that holds less, and no drafter
/// drafts by default whose VRAM leaves less where the model alone has it (`load/drafters`).
pub(crate) const USEFUL_CONTEXT: u32 = 65_536;

/// The quants above the 8-bit ones, which are never named: half or full precision is no better than
/// 8 bits for these models and twice the bytes (the owner's decision on #187, 2026-12-06: up to the
/// Q8 quants, `UD-Q8_K_XL` included, for every model; no cap by bits below them).
const ABOVE_Q8: &[&str] = &["BF16", "F16", "F32"];

/// The share of a mixture's experts that VRAM and RAM hold together.
const HELD: f64 = 0.9;

/// The rate at random places below which a drive counts as slow, bytes a second.
const SLOW_DRIVE: f64 = 500e6;

/// The part of the machine's RAM the tier of experts may take without a limit named: it is
/// page-locked, and the machine has other work.
const RAM_SHARE: f64 = 0.75;

/// What the engine needs of its RAM besides the tier of experts and the K and V of the context: step
/// buffers, the prompt cache's floor of checkpoints, the n-gram rows.
const RAM_TO_RUN: u64 = 2 * GIB;

/// What a driver context and the kernels take of a device that is not open yet.
const CONTEXT: u64 = 256 * MIB;

/// The multiprocessors a plan goes by where the driver does not say how many there are (Vulkan).
const UNKNOWN_MULTIPROCESSORS: u32 = 36;

/// What a recommendation goes by.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Machine {
    pub backend: Backend,
    /// The devices a load would use; empty with the reason in `refused`.
    pub devices: Vec<DeviceFacts>,
    /// Whether each of two devices can write the other's memory.
    pub peers: bool,
    pub refused: Option<String>,
    /// All the RAM of the machine.
    pub ram: Option<u64>,
    /// The drive of the models directory.
    pub drive: DriveFacts,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct DriveFacts {
    pub rotational: Option<bool>,
    /// The rate at random places, bytes a second, when it was measured.
    pub random: Option<f64>,
}

impl Machine {
    /// This machine, as a load with `options` would find it with nothing else of this server
    /// loaded. `dir` is where the models are.
    pub(crate) fn survey(options: &LoadOptions, dir: Option<&Path>) -> Self {
        // The load's own choice: another one here would plan on devices the load does not take.
        let (backend, devices) = match crate::load::backend_of(options) {
            Ok((Backend::Vulkan, _)) => (Backend::Vulkan, vulkan(options)),
            Ok((backend, _)) => (backend, native(options, backend)),
            Err(why) => (Backend::Cuda, Err(why)),
        };
        let (devices, refused) = match devices {
            Ok(devices) => (devices, None),
            Err(why) => (Vec::new(), Some(why.to_string())),
        };
        let peer = |a: u32, b: u32| ares_cuda::peer_access(a, b).is_ok_and(|(access, _)| access);
        let peers = backend == Backend::Cuda
            && devices.len() == 2
            && peer(devices[0].ordinal, devices[1].ordinal)
            && peer(devices[1].ordinal, devices[0].ordinal);
        Self {
            backend,
            devices,
            peers,
            refused,
            // What the machine has, or its control group's limit where that is lower.
            ram: ares_runtime::Meminfo::total(),
            drive: DriveFacts {
                rotational: dir.and_then(crate::selfcheck::drive::rotational),
                random: None,
            },
        }
    }
}

/// The devices of `backend` (CUDA or HIP) a load would use, by what the driver and NVML (or the
/// amdgpu driver) report of them; of several, the copy rate a load measures, for the shares of a
/// split (`load::native_rates`).
fn native(options: &LoadOptions, backend: Backend) -> Result<Vec<DeviceFacts>, LoadError> {
    let used = crate::load::usable_native(options, backend)?;
    let rates = crate::load::native_rates(&used);
    let of = |(i, info): (usize, &ares_cuda::DeviceInfo)| DeviceFacts {
        ordinal: info.ordinal,
        room: crate::load::room_before(info).saturating_sub(CONTEXT),
        multiprocessors: info.multiprocessors,
        bandwidth: rates.as_ref().map_or_else(|| crate::load::bandwidth(info), |r| r[i]),
        rate_measured: rates.is_some(),
        total: info.total_memory,
        others: None,
        largest_buffer: u64::MAX,
    };
    Ok(used.iter().enumerate().map(of).collect())
}

/// The Vulkan devices a load would use, in the loader's order. What each has free and how fast
/// it is are known only once it is open.
fn vulkan(options: &LoadOptions) -> Result<Vec<DeviceFacts>, LoadError> {
    let used = crate::load::usable_vulkan(options)?;
    if used.is_empty() {
        return Err(refuse("the Vulkan loader reports no device a load would use"));
    }
    let of = |info: &ares_vulkan::DeviceInfo| DeviceFacts {
        ordinal: info.ordinal,
        room: crate::load::vulkan_room_before(info.ordinal, info.total_memory)
            .saturating_sub(CONTEXT),
        multiprocessors: UNKNOWN_MULTIPROCESSORS,
        bandwidth: 0.0,
        rate_measured: false,
        total: info.total_memory,
        others: None,
        // Not opened, so not known: a recommendation's context may be longer than a load's
        // on a device with a small largest buffer (#257).
        largest_buffer: u64::MAX,
    };
    Ok(used.iter().map(of).collect())
}

/// What one quant would mean on the machine.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct View {
    pub quant: &'static str,
    pub download_bytes: u64,
    /// Whether the model loads at all, by the plan.
    pub fits: bool,
    /// Why this build does not load it on any machine.
    pub refused: Option<String>,
    /// A dense model: the context that fits, for all sequences together.
    pub context: Option<u32>,
    /// A dense model: the bits a weight takes on the devices.
    pub bits: Option<f64>,
    /// A mixture: the share of its experts that VRAM and RAM hold.
    pub vram_share: Option<f64>,
    pub ram_share: Option<f64>,
    /// All of it in words.
    pub text: String,
}

/// Every quant of a model on the machine, and the one Ares recommends.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Recommendation {
    /// The model by its name (`qwen3.8-27b`).
    pub model: &'static str,
    pub title: &'static str,
    /// The recommended quant; `None`: none of them runs here.
    pub quant: Option<&'static str>,
    /// Why that one, or why none.
    pub why: String,
    pub quants: Vec<View>,
}

/// The quant of `named` recommended for a machine.
pub(crate) struct Found {
    pub quant: &'static Quant,
    pub why: String,
}

/// The quant of `named` that `machine` is recommended, for a load with `options`.
pub(crate) fn quant(
    named: &'static Named,
    options: &LoadOptions,
    machine: &Machine,
) -> Result<Found, LoadError> {
    let found = recommend(named, machine, options);
    let quant = found.quant.and_then(|quant| named.quant(quant)).ok_or_else(|| {
        refuse(format!("no quant of {} is recommended for this machine: {}", named.name, found.why))
    })?;
    Ok(Found { quant, why: found.why })
}

/// What a load of `quant` would mean on this machine, in words, with whether it fits. The download
/// is what the load takes of it: with the n-gram table `--ngram-table` names in place of the
/// quant's own (a table by type is fetched, a file is not).
pub(crate) fn view(
    named: &'static Named,
    quant: &'static Quant,
    options: &LoadOptions,
    machine: &Machine,
) -> Result<View, String> {
    let mut found = view_of(named, quant, options, machine)?;
    found.download_bytes = quant.bytes_with(crate::names::table_choice(options, named));
    Ok(found)
}

fn view_of(
    named: &'static Named,
    quant: &'static Quant,
    options: &LoadOptions,
    machine: &Machine,
) -> Result<View, String> {
    if let Some(why) = &machine.refused {
        return Err(why.clone());
    }
    let hollow = |block| {
        let (header, bytes) = named.header_with(quant, block, crate::names::table_type(options));
        Gguf::hollow(&header, bytes).map_err(|e| e.to_string())
    };
    let said = |e: LoadError| e.to_string();
    let (block, dflash, dflash_layers) = drafters_of(named, options);
    // A dense model goes to the dense pipeline's plan, as the load decides by the file.
    if crate::load::is_dense(&hollow(false)?).map_err(said)? {
        // With the block of a fetched drafter where the file has none.
        let gguf = hollow(block)?;
        let outlook =
            |devices: &[DeviceFacts]| outlook::dense(&gguf, options, devices, machine.backend);
        if dflash > 0 {
            // The DFlash drafter lies on one device: the first of a tensor split, the last of a
            // split by layers, the one that holds the model alone.
            let beside = |holds: &dyn Fn(usize) -> bool| {
                let mut devices = machine.devices.clone();
                for (_, device) in devices.iter_mut().enumerate().filter(|(i, _)| holds(*i)) {
                    device.room = device.room.saturating_sub(dflash);
                }
                outlook(&devices)
            };
            let by_layers =
                machine.backend == Backend::Vulkan || options.split == Some(SplitKind::Layer);
            let count = machine.devices.len();
            // The last by the order of the load, which is the one named or that of the copy
            // rates it measures. Those are not known here: then it is the device that leaves the
            // least context, so that no more is said than the load reaches.
            let lasts = match crate::load::fixed_order(options) {
                Some(_) => count.saturating_sub(1)..count,
                None => 0..count,
            };
            let found = match by_layers {
                false => beside(&|i| i == 0),
                true => match beside(&|_| true) {
                    Ok(alone) if alone.split == SplitKind::Single => Ok(alone),
                    all => lasts
                        .map(|last| beside(&|i| i == last))
                        .min_by_key(|found| found.as_ref().map_or(0, |found| found.context))
                        .unwrap_or(all),
                },
            };
            let found = found.map_err(said)?;
            // By default it drafts where it leaves a useful context, as a load decides.
            if options.drafters.is_some() || found.context >= USEFUL_CONTEXT {
                let mut view = dense_view(named, quant, &found);
                view.text += ", with its DFlash drafter";
                return Ok(view);
            }
        }
        let found = outlook(&machine.devices).map_err(said)?;
        Ok(dense_view(named, quant, &found))
    } else {
        // What the block keeps on the device besides the experts' slots: its tensors but its
        // experts' (which are in the tiers), and its pools and buffers.
        let gguf = hollow(false)?;
        let drafter =
            if block { block_on_device(named, quant) + outlook::drafter_rows(&gguf) } else { 0 };
        let drafter = match dflash {
            0 => drafter,
            bytes => {
                drafter
                    + outlook::dflash_bytes(&gguf, options, bytes, dflash_layers).map_err(said)?
            }
        };
        // The context follows the RAM: the plan is made with the RAM the engine would have.
        let options = LoadOptions { ram: Some(engine_ram(options, machine)), ..options.clone() };
        // Vulkan devices that take no host pages (AMD's drivers) share no RAM tier, which only an
        // open device says: a mixture is recommended there by the largest alone.
        let largest = machine.devices.iter().max_by_key(|device| device.total);
        let devices = match (machine.backend, largest) {
            (Backend::Vulkan, Some(largest)) => std::slice::from_ref(largest),
            _ => &machine.devices,
        };
        let found = outlook::experts(
            &gguf,
            &options,
            devices,
            machine.peers,
            drafter,
            dflash_layers,
            machine.backend,
        );
        Ok(match found {
            Ok(found) => expert_view(quant, &found, &options, machine),
            Err(LoadError::NoRoom(why)) => without(quant, None, format!("does not fit: {why}")),
            Err(error) => {
                let why = error.to_string();
                without(quant, Some(why.clone()), format!("does not load: {why}"))
            }
        })
    }
}

/// The drafters a quant of `named` is planned with: whether its MTP block, the bytes of its
/// DFlash drafter and the layers it reads. Without `--drafters` a model that has both is planned
/// with the block, which drafts where nothing is measured; its first load measures whether the
/// DFlash drafter joins it or takes its place, and takes it only where it leaves a useful
/// context.
fn drafters_of(named: &Named, options: &LoadOptions) -> (bool, u64, &'static [u32]) {
    let (bytes, layers) = match &named.dflash {
        Some(dflash) => (dflash.file.bytes, dflash.target_layers),
        None => (0, &[][..]),
    };
    match &options.drafters {
        Some(list) => {
            let dflash = list.contains(&Drafter::Dflash);
            let mtp = list.iter().any(|drafter| *drafter != Drafter::Dflash);
            (mtp, if dflash { bytes } else { 0 }, if dflash { layers } else { &[] })
        }
        None if named.mtp_by_default => (true, 0, &[]),
        None => (false, bytes, layers),
    }
}

/// The bytes of the MTP block of a quant of `named` that lie on the device for good: its tensors
/// but its experts', which are in the tiers like every layer's. Of the block the quant carries as
/// its last layer (`blk.<n>.nextn.*` and the rest of that layer, Qwen4 35B-A3B's), as they are;
/// of the official block, kept in Q4 where its file is in Q8_0, the share of the weights of the
/// model's first layer that are not its experts'.
fn block_on_device(named: &Named, quant: &Quant) -> u64 {
    let tensors = named.tensors(quant, false);
    let fixed = |name: &str| !name.contains("_exps");
    if let Some((block, _)) = tensors.iter().find_map(|tensor| tensor.name.split_once(".nextn.")) {
        let prefix = format!("{block}.");
        let of_block = tensors.iter().filter(|tensor| tensor.name.starts_with(&prefix));
        return of_block.filter(|tensor| fixed(tensor.name)).map(|tensor| tensor.bytes()).sum();
    }
    let first: Vec<_> = tensors.iter().filter(|tensor| tensor.name.starts_with("blk.0.")).collect();
    let elements = |only_fixed: bool| -> u64 {
        let counted = first.iter().filter(|tensor| !only_fixed || fixed(tensor.name));
        counted.map(|tensor| tensor.dims.iter().product::<u64>()).sum()
    };
    let block = named.mtp.as_ref().map_or(0, |mtp| mtp.file.bytes / 17 * 9);
    (block as f64 * elements(true) as f64 / elements(false).max(1) as f64) as u64
}

/// A quant that does not load, for want of room or (`refused`) at all.
fn without(quant: &'static Quant, refused: Option<String>, text: String) -> View {
    View {
        quant: quant.name,
        download_bytes: quant.bytes(),
        fits: false,
        refused,
        context: None,
        bits: None,
        vram_share: None,
        ram_share: None,
        text,
    }
}

/// `161792` as `161 792`, and `1048576` as `1 048 576`.
fn thousands(n: u32) -> String {
    if n < 1000 { n.to_string() } else { format!("{} {:03}", thousands(n / 1000), n % 1000) }
}

/// The bits a weight of `quant` takes on the devices: without the embedding table, which a dense
/// model keeps in host memory, and the MTP block.
fn bits(named: &Named, quant: &Quant) -> f64 {
    let (mut bytes, mut weights) = (0u64, 0u64);
    let tensors = named.tensors(quant, false);
    let inside = tensors.iter().find_map(|tensor| tensor.name.split_once(".nextn."));
    let block = inside.map_or("no such block", |(block, _)| block);
    for tensor in &tensors {
        if tensor.name != "token_embd.weight" && !tensor.name.starts_with(&format!("{block}.")) {
            bytes += tensor.bytes();
            weights += tensor.dims.iter().product::<u64>();
        }
    }
    8.0 * bytes as f64 / weights.max(1) as f64
}

fn dense_view(named: &Named, quant: &'static Quant, found: &outlook::Dense) -> View {
    let fits = found.context >= crate::plan::SINGLE_DEVICE_MIN_CONTEXT;
    let on = crate::load::join(found.devices.iter(), " and ");
    let text = match (fits, found.split) {
        (false, _) => format!(
            "does not fit: {} of the {} a plan may take of the device{} {on}",
            Bytes(found.needs),
            Bytes(found.room),
            if found.devices.len() == 1 { "" } else { "s" },
        ),
        (true, SplitKind::Single) => {
            format!("on device {on} alone, context {}", thousands(found.context))
        }
        (true, split) => format!(
            "{} split over devices {on}, context {}",
            split.name(),
            thousands(found.context)
        ),
    };
    View {
        quant: quant.name,
        download_bytes: quant.bytes(),
        fits,
        refused: None,
        context: Some(found.context),
        bits: Some(bits(named, quant)),
        vram_share: None,
        ram_share: None,
        text,
    }
}

/// The RAM the engine would have for a mixture: the limit named, or a share of the machine's.
fn engine_ram(options: &LoadOptions, machine: &Machine) -> u64 {
    let most = machine.ram.map(|bytes| (bytes as f64 * RAM_SHARE) as u64);
    match (options.ram, most) {
        (Some(named), Some(most)) => named.min(most),
        (Some(named), None) => named,
        (None, most) => most.unwrap_or(0),
    }
}

/// The RAM a tier of experts would have beside the K and V of `kv_ram` bytes.
fn tier(options: &LoadOptions, machine: &Machine, kv_ram: u64) -> u64 {
    engine_ram(options, machine).saturating_sub(RAM_TO_RUN + kv_ram)
}

fn expert_view(
    quant: &'static Quant,
    found: &outlook::Experts,
    options: &LoadOptions,
    machine: &Machine,
) -> View {
    let all = found.experts.max(1) as f64;
    let vram = found.slots.iter().sum::<u64>().min(found.experts);
    let ram = tier(options, machine, found.kv_ram).min(found.experts - vram);
    let left = found.experts - vram - ram;
    let percent = |bytes: u64| 100.0 * bytes as f64 / all;
    let mut text = format!(
        "context {}, experts: VRAM {:.0} %, RAM {:.0} %",
        thousands(found.context),
        percent(vram),
        percent(ram)
    );
    if left > 0 {
        text += &format!(", {:.0} % ({}) on the drive", percent(left), Bytes(left));
        text += &match machine.drive.random {
            Some(rate) if rate > 0.0 => format!(
                "; a pick from there waits about {:.1} ms ({} at {:.1} GB/s)",
                1e3 * found.expert as f64 / rate,
                Bytes(found.expert),
                rate / 1e9
            ),
            _ => "; the drive is not measured".to_owned(),
        };
    }
    View {
        quant: quant.name,
        download_bytes: quant.bytes(),
        fits: true,
        refused: None,
        context: None,
        bits: None,
        vram_share: Some(vram as f64 / all),
        ram_share: Some(ram as f64 / all),
        text,
    }
}

/// Every quant of `named` on `machine` under `options`, and the one Ares recommends.
pub(crate) fn recommend(
    named: &'static Named,
    machine: &Machine,
    options: &LoadOptions,
) -> Recommendation {
    let views = named.quants.iter().map(|quant| view(named, quant, options, machine));
    let judged = views.collect::<Result<Vec<_>, _>>().and_then(|v| Ok((v, is_dense(named)?)));
    let (quants, dense) = match judged {
        Ok(judged) => judged,
        // The same for every quant: a fact of the machine or of the options.
        Err(why) => {
            return Recommendation {
                model: named.name,
                title: named.title,
                quant: None,
                why,
                quants: Vec::new(),
            };
        }
    };
    let (chosen, why) =
        if dense { choose_dense(&quants, options) } else { choose_experts(&quants, machine) };
    let quant = chosen.map(|at| quants[at].quant);
    Recommendation { model: named.name, title: named.title, quant, why, quants }
}

/// Whether the model runs on the dense pipeline, by the header of a quant, as a load decides by the
/// file ([`crate::load::is_dense`]).
pub(crate) fn is_dense(named: &Named) -> Result<bool, String> {
    let quant = named.quants.first().ok_or_else(|| format!("{} has no quant", named.title))?;
    let (header, bytes) = named.header(quant, false);
    let gguf = Gguf::hollow(&header, bytes).map_err(|e| e.to_string())?;
    crate::load::is_dense(&gguf).map_err(|e| e.to_string())
}

/// Whether Ares may recommend the quant: unsloth's dynamic ones, up to the 8-bit ones.
fn dynamic(view: &View) -> bool {
    view.quant.strip_prefix("UD-").is_some_and(|kind| !ABOVE_Q8.contains(&kind))
}

fn choose_dense(views: &[View], options: &LoadOptions) -> (Option<usize>, String) {
    // A context that is named has to fit, or the load is refused.
    let rungs = match options.context {
        Some(context) => vec![(RUNGS[0].0, context), (0.0, context)],
        None => RUNGS.to_vec(),
    };
    for (least_bits, context) in rungs {
        let meets = |view: &View| {
            dynamic(view)
                && view.fits
                && view.bits.is_some_and(|bits| bits >= least_bits)
                && view.context.is_some_and(|fits| fits >= context)
        };
        if let Some(at) = views.iter().rposition(meets) {
            let view = &views[at];
            let why = format!(
                "{}, {:.1} bits a weight: the largest with room for {} tokens{}",
                view.text,
                view.bits.unwrap_or(0.0),
                thousands(context),
                if least_bits > 0.0 { "" } else { ", in fewer bits than a larger card would hold" }
            );
            return (Some(at), why);
        }
    }
    (None, none_fits(views))
}

/// Why no quant is recommended: what the smallest that this build loads says.
fn none_fits(views: &[View]) -> String {
    match views.iter().find(|view| view.refused.is_none()) {
        Some(view) => format!("none fits; the smallest, {}, {}", view.quant, view.text),
        None => "this build loads none of its quants".to_owned(),
    }
}

fn choose_experts(views: &[View], machine: &Machine) -> (Option<usize>, String) {
    let slow = machine.drive.rotational == Some(true)
        || machine.drive.random.is_some_and(|rate| rate < SLOW_DRIVE);
    let least = if slow { 1.0 } else { HELD };
    let held = |view: &View| view.vram_share.unwrap_or(0.0) + view.ram_share.unwrap_or(0.0);
    // A byte short of everything is everything.
    let meets = |view: &View| dynamic(view) && view.fits && held(view) >= least - 1e-6;
    if let Some(at) = views.iter().rposition(meets) {
        let why = format!(
            "{}: the largest of which VRAM and RAM hold {} beside the K and V of its context",
            views[at].text,
            if slow { "everything, as the drive is slow" } else { "nine tenths" }
        );
        return (Some(at), why);
    }
    match views.iter().position(|view| dynamic(view) && view.fits) {
        Some(at) => {
            let why = format!(
                "{}: the smallest, and it will be slow, since VRAM and RAM hold {:.0} % of its \
                 experts",
                views[at].text,
                100.0 * held(&views[at])
            );
            (Some(at), why)
        }
        None => (None, none_fits(views)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "qwen3.8-27b";
    const MIXTURE: &str = "qwen3.8-flash-next";
    const QWEN4: &str = "qwen4-35b-a3b";

    /// A device with `gib` GiB a plan may take; its multiprocessors, bus and clock.
    fn card(ordinal: u32, gib: f64, sms: u32, bus: u32, mhz: u32, total: u64) -> DeviceFacts {
        DeviceFacts {
            ordinal,
            room: (gib * GIB as f64) as u64,
            multiprocessors: sms,
            bandwidth: f64::from(bus) * f64::from(mhz) * 1e6,
            rate_measured: false,
            total: total * GIB,
            others: None,
            largest_buffer: u64::MAX,
        }
    }

    fn rtx_4070(ordinal: u32, gib: f64) -> DeviceFacts {
        card(ordinal, gib, 46, 192, 10_501, 12)
    }

    fn rtx_3060(ordinal: u32, gib: f64) -> DeviceFacts {
        card(ordinal, gib, 28, 192, 7_501, 12)
    }

    fn rtx_4060_ti(ordinal: u32) -> DeviceFacts {
        card(ordinal, 15.3, 34, 128, 9_001, 16)
    }

    fn machine(devices: Vec<DeviceFacts>, peers: bool, ram: u64) -> Machine {
        Machine {
            backend: Backend::Cuda,
            devices,
            peers,
            refused: None,
            ram: Some(ram * GIB),
            drive: DriveFacts { rotational: Some(false), random: Some(3.1e9) },
        }
    }

    fn options() -> LoadOptions {
        LoadOptions::new("")
    }

    fn of(model: &str, machine: &Machine) -> Recommendation {
        of_with(model, machine, &options())
    }

    fn of_with(model: &str, machine: &Machine, options: &LoadOptions) -> Recommendation {
        recommend(ares_hub::table::named(model).unwrap(), machine, options)
    }

    fn view<'a>(found: &'a Recommendation, quant: &str) -> &'a View {
        found.quants.iter().find(|view| view.quant == quant).unwrap()
    }

    /// The rows of the Qwen4 35B-A3B table in `docs/user/hardware.md`: the
    /// largest quant whose experts all lie in VRAM and RAM, and the
    /// recommendation, from the code for these four machines at the default
    /// context.
    #[test]
    fn the_hardware_doc_rows_are_the_codes() {
        let machines = [
            (
                "one 12 GiB card, 16 GiB of RAM",
                machine(vec![rtx_4070(0, 11.3)], false, 16),
                "UD-Q3_K_XL",
                "UD-IQ4_XS",
            ),
            (
                "one 12 GiB card, 31 GiB of RAM",
                machine(vec![rtx_4070(0, 11.3)], false, 31),
                "UD-Q6_K_XL",
                "UD-Q6_K_XL",
            ),
            (
                "two 12 GiB cards, 31 GiB of RAM",
                machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], true, 31),
                "UD-Q8_K_XL",
                "UD-Q8_K_XL",
            ),
            (
                "one 16 GiB card, 62 GiB of RAM",
                machine(vec![rtx_4060_ti(0)], false, 62),
                "UD-Q8_K_XL",
                "UD-Q8_K_XL",
            ),
        ];
        let named = ares_hub::table::named(QWEN4).unwrap();
        for (name, machine, up_to, recommended) in machines {
            let rec = of(QWEN4, &machine);
            let held = named
                .quants
                .iter()
                .filter_map(|quant| {
                    let view = view(&rec, quant.name);
                    let share = view.vram_share? + view.ram_share?;
                    (share >= 1.0 - 1e-6).then_some((quant.name, quant.bytes()))
                })
                .max_by_key(|(_, bytes)| *bytes)
                .map(|(quant, _)| quant)
                .expect("a quant whose experts all lie in VRAM and RAM");
            assert_eq!(held, up_to, "{name}");
            assert_eq!(rec.quant, Some(recommended), "{name}: {}", rec.why);
        }
    }

    #[test]
    fn the_development_machine() {
        let machine = machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], true, 31);
        let dense = of(MODEL, &machine);
        assert_eq!(dense.quant, Some("UD-Q4_K_M"), "{}", dense.why);
        assert_eq!(dense.quants.len(), 26);
        let chosen = view(&dense, "UD-Q4_K_M");
        assert!(
            chosen.text.starts_with("tensor split over devices 0 and 1, context 1"),
            "{chosen:?}"
        );
        assert!(view(&dense, "UD-IQ1_S").text.starts_with("on device 0 alone, context "));
        assert!(!view(&dense, "BF16").fits, "{}", view(&dense, "BF16").text);
        assert!(view(&dense, "BF16").text.starts_with("does not fit: "));

        // The context's K and V in RAM are counted (#187): VRAM and RAM hold all of UD-Q2_0.
        let mixture = of(MIXTURE, &machine);
        assert_eq!(mixture.quant, Some("UD-Q2_0"), "{}", mixture.why);
        let chosen = view(&mixture, "UD-IQ2_XS");
        assert!(chosen.text.contains(", experts: VRAM "), "{}", chosen.text);
        assert!(chosen.text.contains("a pick from there waits about 0."), "{}", chosen.text);

        // Qwen4 35B-A3B: up to UD-Q8_K_XL, no cap by bits below it (#187), the largest whose
        // experts VRAM and RAM hold beside the K and V of the context its plan gives (its
        // default 262144 tokens).
        let qwen4 = of(QWEN4, &machine);
        assert_eq!(qwen4.quant, Some("UD-Q8_K_XL"), "{}", qwen4.why);
        assert_eq!(qwen4.quants.len(), 23);
        assert!(view(&qwen4, "UD-IQ2_XXS").text.contains("experts: VRAM 100 %, RAM 0 %"));

        // Muse Glimmer 1.5 30B is dense too: its quant is recommended by the dense rule
        // (room for the context and the bits), not by the share of experts VRAM and RAM hold.
        let muse = of("muse-glimmer", &machine);
        assert!(muse.quant.is_some(), "{}", muse.why);
        assert_eq!(muse.quants.len(), 16);
        assert!(muse.why.contains("bits a weight"), "{}", muse.why);
    }

    /// Muse Glimmer's pick by name on 24, 16 and 12 GiB is the same before and
    /// after its default context changed from 131072 to 262144: the rungs stay
    /// at 131072 and the outlook's context is the smaller of what fits and the
    /// wish.
    #[test]
    fn muse_quant_does_not_change_with_the_new_default() {
        const MUSE: &str = "muse-glimmer";
        let machines = [
            (
                "24 GiB",
                machine(vec![card(0, 23.2, 128, 384, 10_501, 24)], false, 64),
                "UD-Q5_K_XL",
                220_416,
            ),
            ("16 GiB", machine(vec![rtx_4060_ti(0)], false, 62), "UD-Q3_K_XL", 262_144),
            ("12 GiB", machine(vec![rtx_4070(0, 11.3)], false, 31), "UD-IQ2_XXS", 148_096),
        ];
        for (name, machine, quant, context) in machines {
            let after = of(MUSE, &machine);
            assert_eq!(after.quant, Some(quant), "{name}: {}", after.why);
            assert_eq!(view(&after, quant).context, Some(context), "{name}");
            // Before the new default the outlook's context was capped at 131072.
            let mut before = after.quants.clone();
            for view in &mut before {
                view.context = view.context.map(|tokens| tokens.min(131_072));
            }
            let (at, _) = choose_dense(&before, &options());
            assert_eq!(before[at.expect("a quant is chosen")].quant, quant, "{name}");
        }
    }

    #[test]
    fn the_test_machine() {
        let machine = machine(vec![rtx_4060_ti(0)], false, 62);
        let dense = of(MODEL, &machine);
        assert_eq!(dense.quant, Some("UD-IQ3_S"), "{}", dense.why);
        // Beside the K and V of its context in RAM (and the f16 pooled keys), UD-IQ4_XS is held
        // to more than nine tenths. It is the larger of the two (93.67 GB, UD-Q3_K_XL 89.46 GB): the
        // pick moves up because the VRAM that f16 keys free brings it above nine tenths.
        let mixture = of(MIXTURE, &machine);
        assert_eq!(mixture.quant, Some("UD-IQ4_XS"), "{}", mixture.why);
        // The 35B: up to UD-Q8_K_XL, which VRAM and RAM hold beside the K and V of its
        // default context of 262 144 tokens in RAM.
        let qwen4 = of(QWEN4, &machine);
        assert_eq!(qwen4.quant, Some("UD-Q8_K_XL"), "{}", qwen4.why);
    }

    #[test]
    fn two_small_cards_that_do_not_reach_each_other() {
        let machine = machine(vec![rtx_3060(0, 10.9), rtx_3060(1, 11.5)], false, 62);
        let dense = of(MODEL, &machine);
        assert_eq!(dense.quant, Some("UD-Q4_K_M"), "{}", dense.why);
        let mixture = of(MIXTURE, &machine);
        assert_eq!(mixture.quant, Some("UD-IQ4_XS"), "{}", mixture.why);
    }

    #[test]
    fn one_card() {
        let small = machine(vec![rtx_4070(0, 11.3)], false, 32);
        let dense = of(MODEL, &small);
        assert_eq!(dense.quant, Some("UD-IQ2_XS"), "{}", dense.why);
        let mixture = of(MIXTURE, &small);
        assert_eq!(mixture.quant, Some("UD-IQ1_M"), "{}", mixture.why);
        assert!(mixture.why.contains("it will be slow"), "{}", mixture.why);

        let large = machine(vec![card(0, 23.2, 128, 384, 10_501, 24)], false, 64);
        let dense = of(MODEL, &large);
        assert_eq!(dense.quant, Some("UD-Q4_K_XL"), "{}", dense.why);
        let mixture = of(MIXTURE, &large);
        assert_eq!(mixture.quant, Some("UD-IQ4_XS"), "{}", mixture.why);
    }

    /// The MTP block's experts are in the tiers: what it keeps on the device is the rest.
    #[test]
    fn the_block_on_the_device_is_its_tensors_but_its_experts() {
        for name in ["qwen4-35b-a3b", MIXTURE] {
            let named = ares_hub::table::named(name).unwrap();
            let quant = &named.quants[0];
            let tensors = named.tensors(quant, false);
            let carried = tensors.iter().find_map(|tensor| tensor.name.split_once(".nextn."));
            let whole = match carried {
                Some((block, _)) => {
                    let prefix = format!("{block}.");
                    let of_block = tensors.iter().filter(|tensor| tensor.name.starts_with(&prefix));
                    of_block.map(|tensor| tensor.bytes()).sum()
                }
                None => {
                    named.mtp.as_ref().expect("the model carries an MTP block").file.bytes / 17 * 9
                }
            };
            let kept = block_on_device(named, quant);
            assert!(kept > 0 && kept * 4 < whole, "{name}: {kept} of {whole}");
        }
    }

    #[test]
    fn what_is_named_changes_the_answer() {
        let machine = machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], true, 31);
        // A short context leaves room for more bits.
        let short = LoadOptions { context: Some(8192), ..options() };
        let dense = of_with(MODEL, &machine, &short);
        let found = dense.quant.unwrap();
        assert!(["UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K"].contains(&found), "{found}: {}", dense.why);
        // And one that only the small quants hold.
        let long = LoadOptions { context: Some(250_000), ..options() };
        let dense = of_with(MODEL, &machine, &long);
        assert_eq!(dense.quant, Some("UD-Q3_K_XL"), "{}", dense.why);
        // Less RAM: fewer experts are held.
        let tight = LoadOptions { ram: Some(8 * GIB), ..options() };
        let mixture = of_with(MIXTURE, &machine, &tight);
        assert_eq!(mixture.quant, Some("UD-IQ1_M"), "{}", mixture.why);
        // No drafter: its room is the model's.
        let none = LoadOptions { drafters: Some(Vec::new()), ..options() };
        let without = of_with(MODEL, &machine, &none);
        let context = |found: &Recommendation| view(found, "UD-Q4_K_XL").context.unwrap();
        assert!(context(&without) > context(&of(MODEL, &machine)));
    }

    /// Muse Glimmer drafts with its DFlash drafter by default, which is counted where it leaves a
    /// useful context, as a load decides; named, it is counted in every case.
    #[test]
    fn a_default_dflash_drafter_is_counted_where_it_leaves_a_useful_context() {
        const MUSE: &str = "muse-glimmer";
        let two = machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], true, 31);
        let none = LoadOptions { drafters: Some(Vec::new()), ..options() };
        let named = LoadOptions { drafters: Some(vec![Drafter::Dflash]), ..options() };
        let quant = "UD-Q4_K_XL";
        let with = of(MUSE, &two);
        assert!(view(&with, quant).text.ends_with(", with its DFlash drafter"), "{with:?}");
        assert!(!view(&of_with(MUSE, &two, &none), quant).text.contains("drafter"));
        // One card of 12 GiB holds the smallest quant with a long context, or the drafter.
        let one = machine(vec![rtx_4070(0, 11.3)], false, 31);
        let quant = with.quants.iter().map(|view| view.quant).find(|quant| {
            let alone = of_with(MUSE, &one, &none);
            let drafts = of_with(MUSE, &one, &named);
            let context = |found: &Recommendation| view(found, quant).context.unwrap_or(0);
            context(&alone) >= USEFUL_CONTEXT && context(&drafts) < USEFUL_CONTEXT
        });
        let quant = quant.expect("a quant the drafter leaves no useful context");
        let by_default = of(MUSE, &one);
        assert_eq!(view(&by_default, quant), view(&of_with(MUSE, &one, &none), quant));
    }

    /// Under a split by layers the drafter lies on the last device of the load's order. Where
    /// `--devices` gives the order it is known; where the load measures it, the outlook says the
    /// context of the worse place, in whichever order the driver lists the cards.
    #[test]
    fn a_dflash_drafter_on_a_device_not_known_yet_is_counted_at_the_worst() {
        const MUSE: &str = "muse-glimmer";
        let drafts = LoadOptions { drafters: Some(vec![Drafter::Dflash]), ..options() };
        let named = LoadOptions { devices: Some(vec![0, 1]), ..drafts.clone() };
        let context = |devices: Vec<DeviceFacts>, options: &LoadOptions| {
            let vulkan = Machine { backend: Backend::Vulkan, ..machine(devices, false, 31) };
            view(&of_with(MUSE, &vulkan, options), "UD-Q4_K_XL").context.unwrap()
        };
        let small = |ordinal| card(ordinal, 9.0, 36, 192, 7_501, 10);
        let large = |ordinal| card(ordinal, 15.3, 36, 192, 7_501, 16);
        let small_first = || vec![small(0), large(1)];
        let small_last = || vec![large(0), small(1)];
        let on_large = context(small_first(), &named);
        let on_small = context(small_last(), &named);
        assert!(on_small < on_large, "{on_small} {on_large}");
        assert!(context(small_first(), &drafts) < on_large);
        assert_eq!(context(small_last(), &drafts), on_small);
    }

    #[test]
    fn a_drive_that_turns_or_is_slow_holds_none_of_the_experts() {
        let fast = machine(vec![rtx_4060_ti(0)], false, 62);
        let held = |found: &Recommendation| {
            let view = view(found, found.quant.unwrap());
            view.vram_share.unwrap() + view.ram_share.unwrap()
        };
        assert!(held(&of(MIXTURE, &fast)) < 1.0);
        for drive in [
            DriveFacts { rotational: Some(true), random: None },
            DriveFacts { rotational: Some(false), random: Some(200e6) },
        ] {
            let found = of(MIXTURE, &Machine { drive, ..fast.clone() });
            assert!(held(&found) > 0.999, "{}", found.why);
            assert!(found.why.contains("as the drive is slow"), "{}", found.why);
        }
        let dev = machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], true, 31);
        let unknown = Machine { drive: DriveFacts::default(), ..dev };
        let found = of(MIXTURE, &unknown);
        let on_drive: Vec<&View> =
            found.quants.iter().filter(|view| view.text.contains("on the drive")).collect();
        assert!(!on_drive.is_empty(), "{found:?}");
        assert!(on_drive.iter().all(|view| view.text.contains("drive is not measured")));
    }

    #[test]
    fn a_quant_this_build_does_not_load_is_known_before_it_is_fetched() {
        let large = machine(vec![card(0, 46.0, 128, 384, 10_501, 48)], false, 128);
        let refused = |model| {
            let found = of(model, &large);
            let refused = found.quants.iter().filter(|view| view.refused.is_some());
            refused.map(|view| (view.quant, view.text.clone())).collect::<Vec<_>>()
        };
        assert_eq!(refused(MODEL), []);
        // Its experts have gates and ups of two types, which the expert kernels do not take.
        let found = refused(MIXTURE);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].0, "UD-IQ1_S");
        assert!(found[0].1.contains("the expert kernels take one type for both"), "{found:?}");
        // None of Mistral 5 Nano's quants meets a refusal of the load.
        assert_eq!(refused("mistral-5-nano"), []);
    }

    #[test]
    fn a_machine_that_runs_none_says_why() {
        let none = Machine {
            refused: Some("the CUDA driver reports no device".to_owned()),
            ..machine(Vec::new(), false, 32)
        };
        for model in [MODEL, MIXTURE] {
            let found = of(model, &none);
            assert_eq!((found.quant, found.quants.len()), (None, 0));
            assert_eq!(found.why, "the CUDA driver reports no device");
        }
        let named = ares_hub::table::named(MODEL).unwrap();
        let error = quant(named, &options(), &none).map(|found| found.quant.name).unwrap_err();
        assert!(error.to_string().contains("no quant of qwen3.8-27b is recommended"), "{error}");

        // A card nothing fits on.
        let tiny = machine(vec![card(0, 3.5, 8, 128, 7_000, 4)], false, 32);
        let found = of(MODEL, &tiny);
        assert_eq!(found.quant, None);
        assert!(found.why.contains("the smallest, UD-IQ1_S, does not fit"), "{}", found.why);
        let found = of(MIXTURE, &tiny);
        assert_eq!(found.quant, None, "{}", found.why);
    }

    #[test]
    fn through_vulkan_the_dense_model_and_the_mixture_run() {
        let vulkan =
            Machine { backend: Backend::Vulkan, ..machine(vec![rtx_4060_ti(0)], false, 62) };
        assert!(of(MODEL, &vulkan).quant.is_some());
        // The mixtures on one Vulkan device keep their K and V beyond page 0 in RAM, as on CUDA:
        // the plan by numbers gives the context a CUDA device of the same room gives.
        let cuda = machine(vec![rtx_4060_ti(0)], false, 62);
        let context = |found: &Recommendation, quant: &str| {
            let text = &view(found, quant).text;
            let at = text.find("context ").unwrap_or_else(|| panic!("{text}"));
            text[at..].split(',').next().unwrap().to_owned()
        };
        for model in [MIXTURE, QWEN4] {
            let (on_vulkan, on_cuda) = (of(model, &vulkan), of(model, &cuda));
            let quant = on_vulkan.quant.unwrap_or_else(|| panic!("{}", on_vulkan.why));
            assert_eq!(context(&on_vulkan, quant), context(&on_cuda, quant), "{model}");
        }
    }

    #[test]
    fn only_dynamic_quants_are_recommended_and_the_others_are_listed() {
        let large = machine(vec![card(0, 46.0, 128, 384, 10_501, 48)], false, 64);
        let found = of(MODEL, &large);
        // No cap by bits below 8 (#187): the largest, UD-Q8_K_XL; BF16 never.
        assert_eq!(found.quant, Some("UD-Q8_K_XL"), "{}", found.why);
        for other in ["Q4_0", "Q4_1", "Q8_0", "UD-Q8_K_XL"] {
            assert!(view(&found, other).fits, "{other}");
        }
        let bits = |quant: &str| view(&found, quant).bits.unwrap();
        assert!((4.4..4.6).contains(&bits("UD-Q4_K_S")), "{}", bits("UD-Q4_K_S"));
        assert!((15.9..16.1).contains(&bits("BF16")), "{}", bits("BF16"));
        assert_eq!(thousands(161_792), "161 792");
        assert_eq!(thousands(512), "512");
        assert_eq!(thousands(1_048_576), "1 048 576");
    }

    /// A `--ubatch-size` above what the devices would give asks for the width of the
    /// micro-batches of a prompt read layer by layer, whose scratch the expert slots lend for
    /// the pass (#409): the outlook keeps the own scratch at the device default, as a load
    /// does, and reports the same slots, context and shares as without the flag.
    #[test]
    fn a_large_ubatch_size_is_lent_not_kept_in_the_outlook() {
        let machine = machine(vec![rtx_4070(0, 11.3)], false, 31);
        let default = of(QWEN4, &machine);
        let large = of_with(QWEN4, &machine, &LoadOptions { ubatch: Some(8192), ..options() });
        assert_eq!(large.quant, default.quant);
        assert_eq!(large.quants, default.quants);
    }

    /// A mixture under a layer split counts the held taps of its DFlash drafter on the devices
    /// before the head, from the target layers the table names.
    #[test]
    fn a_mixture_counts_the_held_taps_of_a_dflash_drafter_under_a_layer_split() {
        use ares_hub::table::{File, Licence, Single};
        const FLASH: &str = "qwen3.8-flash-next";
        let machine = machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], false, 31);
        let asked = LoadOptions {
            split: Some(SplitKind::Layer),
            drafters: Some(vec![Drafter::Dflash]),
            ..options()
        };
        let named = ares_hub::table::named(FLASH).unwrap();
        let quant = named.quant("UD-IQ2_XS").unwrap();
        let copy = |single: &Single, layers: &'static [u32]| Single {
            source: single.source,
            file: File {
                path: single.file.path,
                bytes: single.file.bytes,
                sha256: single.file.sha256,
                older: single.file.older,
            },
            target_layers: layers,
        };
        let dflash = named.dflash.as_ref().expect("Flash-Next has a DFlash drafter");
        let without = Box::leak(Box::new(Named {
            name: named.name,
            title: named.title,
            architecture: named.architecture,
            licence: Licence { name: named.licence.name, link: named.licence.link },
            source: named.source,
            quants: named.quants,
            mtp: named.mtp.as_ref().map(|mtp| copy(mtp, &[])),
            mtp_by_default: named.mtp_by_default,
            older_mtp: named.older_mtp,
            dflash: Some(copy(dflash, &[])),
            mmproj: named.mmproj.as_ref().map(|mmproj| copy(mmproj, &[])),
            tables: named.tables,
            family: named.family,
            shape: named.shape,
            types: named.types,
        }));
        let with_taps = view_of(named, quant, &asked, &machine).unwrap();
        let without_taps = view_of(without, quant, &asked, &machine).unwrap();
        assert!(with_taps.fits && without_taps.fits, "{with_taps:?} {without_taps:?}");
        assert!(
            with_taps.vram_share.unwrap() < without_taps.vram_share.unwrap(),
            "{with_taps:?} {without_taps:?}"
        );
    }

    /// The outlook of a mixture under `--split layer --shares` places the layers at the bounds
    /// the shares name, as the load does (#413): other shares give another plan, and shares
    /// that are not one a device are refused as the load refuses them.
    #[test]
    fn the_outlook_of_a_layer_split_takes_the_shares() {
        use crate::plan::SplitKind;
        let machine = machine(vec![rtx_4070(0, 11.3), rtx_3060(1, 11.5)], false, 31);
        let shares = |shares: &[f64]| {
            let asked = LoadOptions {
                split: Some(SplitKind::Layer),
                shares: Some(shares.to_vec()),
                ..options()
            };
            of_with(QWEN4, &machine, &asked)
        };
        let (even, uneven) = (shares(&[0.5, 0.5]), shares(&[0.9, 0.1]));
        assert_ne!(even.quants, uneven.quants);
        let three = shares(&[0.5, 0.3, 0.2]);
        let refused: Vec<&View> =
            three.quants.iter().filter(|view| view.refused.is_some()).collect();
        assert_eq!(refused.len(), three.quants.len(), "{three:?}");
        assert!(refused[0].text.contains("--shares: name one positive share per device"));
    }
}
