//! Loading a model: from a GGUF file and what the operator asked for to a
//! running [`Runtime`] on the devices, with an account of every decision and
//! of where the memory went.
//!
//! The order is: read the file, look at the devices, decide (which devices,
//! which split, which shares, how many sequences, how much context), log the
//! decision with its reasons, load, log what it took. What the operator named
//! is taken as it is and judged by the devices' ledgers at load; what was
//! left open comes from numbers the devices and the model give (`plan`, and
//! the model's own estimate in `ares-model`).
//!
//! - `phases.rs` is the skeleton of every load: its phases in their order
//!   (the plan, before a device is touched; the devices, the split, the
//!   context and the model built; the host RAM; the start; a mixture's
//!   warm-up; the price of a step; what it took), with a line in the log as
//!   each begins and as it ends.
//! - `dense.rs` loads a dense model, all of it on the devices; `qwen4exp.rs`
//!   a mixture of experts whose dense parts are on the devices and whose
//!   experts follow the router through slots in VRAM, a tier in RAM and the
//!   file. Each fills in the skeleton's phases.
//! - `files.rs` reads what a load needs besides the model file: the
//!   drafters, the draft vocabulary, the projector, the chat template.
//! - `fetch.rs` fetches the files of a model by name that are not there.
//! - `drafters.rs` finds and fetches the drafters of a load, writes them smaller
//!   and chooses which file of each is kept, by `acceptance.rs`.
//! - `devices.rs` opens and describes the devices and their links.
//! - `ram.rs` is the host RAM of both: one limit, what the engine needs to
//!   run, and the machine it follows (`Budget`).
//! - `vram.rs` is what the engine leaves on each device: the cap of `--vram`,
//!   or a reserve for other programs where the device shows the need.
//! - `placement.rs` says where the memory of a Vulkan device went: its heaps and
//!   memory types, every large allocation, and after the load what the driver and
//!   the kernel count, with a warning where it lives in system memory.
//! - `start.rs` is the start phase both share: the runtime's settings, the
//!   start, what the engine found when it started; and the price of a step.

mod acceptance;
mod dense;
mod devices;
mod drafters;
mod fetch;
pub(crate) mod files;
mod host;
mod host_heap;
mod no_gpu;
mod phases;
mod placement;
mod products;
mod qwen4exp;
mod ram;
mod start;
mod vram;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ares_api::Engine;
use ares_core::units::{Bytes, MIB};
use ares_gguf::Gguf;
use ares_hub::Hub;
use ares_runtime::{DropWatch, LateWriters, Runtime};

pub use devices::list_devices;
pub(crate) use devices::{
    DeviceFacts, Held, bandwidth, cuda_rates, default_backend, fixed_order, usable_cuda,
    usable_vulkan,
};
pub(crate) use drafters::LIMIT as DRAFTERS_LIMIT;
pub(crate) use drafters::chosen_since as drafters_chosen;
pub(crate) use drafters::downloading as drafters_downloading;
#[cfg(test)]
pub(crate) use fetch::hub_server;
pub(crate) use files::chat_options;
pub use ram::{follow, machine};
pub use vram::set_vram_cap;
pub(crate) use vram::{room_before, vulkan_room_before};

use crate::models::{LoadFailure, Loader, Site, Unit};
use crate::plan::LoadOptions;
use crate::progress::fact;

/// Memory of every device that the engine leaves unreserved: for what the
/// driver takes besides the engine's own buffers (its context, the kernels'
/// code) and for whatever else lives on the card.
pub(crate) const VRAM_HEADROOM: u64 = 256 * MIB;

/// The signature of every model's load, called from `load_until`.
type ModelLoad =
    fn(Gguf, &LoadOptions, &Site, &Arc<AtomicBool>, Instant) -> Result<Loaded, LoadError>;

/// One architecture of a model this build loads as a main model: its `general.architecture`,
/// the pipeline its files run on and the load that runs it. [`MODEL_ARCHITECTURES`] is the one
/// table `load_until` dispatches through and `ares --help-json` lists, so an architecture cannot
/// be loaded without being named there.
struct ModelArchitecture {
    name: &'static str,
    /// Whether a file of it runs on the dense pipeline; the others run on the mixtures'.
    dense: fn(&Gguf) -> Result<bool, LoadError>,
    load: ModelLoad,
}

/// The architectures that have an implementation on the devices, in the stable order
/// `ares --help-json` lists them. Drafter files (`dflash`, the MTP blocks) are not main models.
const MODEL_ARCHITECTURES: &[ModelArchitecture] = &[
    ModelArchitecture {
        name: ares_model::qwen35::config::ARCHITECTURE,
        dense: |_| Ok(true),
        load: load_qwen35,
    },
    ModelArchitecture {
        name: ares_model::qwen4exp::config::ARCHITECTURE,
        dense: dense_qwen4,
        load: load_qwen4exp,
    },
    ModelArchitecture {
        name: ares_model::muse_glimmer::config::ARCHITECTURE,
        dense: |_| Ok(true),
        load: load_muse_glimmer,
    },
];

/// The `general.architecture` values of the models this build loads as a main model, in a
/// stable order: the list `ares --help-json` gives as `architectures`.
pub fn architectures() -> impl Iterator<Item = &'static str> {
    MODEL_ARCHITECTURES.iter().map(|architecture| architecture.name)
}

/// Whether `architecture` is one of the models this build loads as a main model.
pub fn is_implemented(architecture: &str) -> bool {
    architectures().any(|name| name == architecture)
}

/// Whether the model of `gguf` (which may be a header alone) runs on the dense pipeline, all of it
/// on the devices, and not on the mixtures': [`MODEL_ARCHITECTURES`] says so of each architecture.
pub(crate) fn is_dense(gguf: &Gguf) -> Result<bool, LoadError> {
    let architecture = gguf.architecture().ok_or(LoadError::NoArchitecture)?;
    let model = MODEL_ARCHITECTURES
        .iter()
        .find(|model| model.name == architecture)
        .ok_or_else(|| LoadError::Architecture(architecture.to_owned()))?;
    (model.dense)(gguf)
}

/// Why a model could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("cannot open the model: {0}")]
    Open(#[from] ares_gguf::Error),
    #[error(
        "the model file declares no architecture (general.architecture), so there is nothing \
         to run it with"
    )]
    NoArchitecture,
    /// The file is a model this build has no device implementation for.
    #[error(
        "the model architecture '{0}' has no implementation on the devices: this build runs \
         {implemented}",
        implemented = architecture_names()
    )]
    Architecture(String),
    /// What the operator asked for cannot be done; the message says why.
    #[error("{0}")]
    Options(String),
    #[error("devices: {0}")]
    Cuda(#[from] ares_cuda::Error),
    #[error("devices: {0}")]
    Gpu(#[from] ares_gpu::Error),
    #[error("the model cannot be set up: {0}")]
    Model(String),
    #[error("the model could not be loaded onto the devices: {0}")]
    Start(String),
    /// The devices or the RAM limit cannot hold the model next to the other
    /// models of this server, which could be unloaded for it.
    #[error("{0}")]
    NoRoom(String),
}

/// A DFlash drafter file with the keys its configuration needs, for tests that only read its
/// configuration (no tensors). `tap` is written to `dflash.target_feature_tap` when some.
#[cfg(test)]
pub(crate) fn test_dflash_file(
    path: &std::path::Path,
    tap: Option<&str>,
) -> ares_model::dflash::File {
    let key = |what: &str| format!("dflash.{what}");
    let values = vec![0.0f32; 64 * 8];
    let mut builder = ares_gguf::GgufBuilder::new()
        .str("general.architecture", ares_model::dflash::ARCHITECTURE)
        .u32(&key("block_count"), 1)
        .u32(&key("context_length"), 4096)
        .u32(&key("embedding_length"), 64)
        .u32(&key("feed_forward_length"), 64)
        .u32(&key("attention.head_count"), 2)
        .u32(&key("attention.head_count_kv"), 1)
        .bool(&key("attention.causal"), false)
        .f32(&key("rope.freq_base"), 10000.0)
        .f32(&key("attention.layer_norm_rms_epsilon"), 1e-6)
        .u32(&key("attention.key_length"), 32)
        .u32(&key("attention.value_length"), 32)
        .u32(&key("block_size"), 4)
        .u32(&key("conv_kernel_size"), 2)
        .u32(&key("conv_group_size"), 16)
        .u32(&key("selector_rank"), 8)
        .u32(&key("selector_top_k"), 4)
        .u32_array(&key("target_layers"), &[1])
        .u32(&key("attention.sliding_window"), 64)
        .bool_array(&key("attention.sliding_window_pattern"), &[true])
        .str_array("tokenizer.ggml.tokens", &["a", "b"])
        .u32("tokenizer.ggml.mask_token_id", 0)
        .tensor_f32("selector_hidden.weight", &[64, 8], &values)
        .tensor_f32("blk.0.attn_conv_proj.weight", &[64, 8], &values);
    if let Some(tap) = tap {
        builder = builder.str(&key("target_feature_tap"), tap);
    }
    std::fs::write(path, builder.build()).unwrap();
    let gguf = Gguf::open(path).unwrap();
    let config = ares_model::dflash::Config::from_gguf(&gguf).unwrap();
    ares_model::dflash::File { gguf, config }
}

/// `error`, a lack of memory, as a load next to other models sees it: room
/// that unloading one of them can make.
pub(crate) fn short(site: &Site, error: LoadError) -> LoadError {
    if site.beside { LoadError::NoRoom(error.to_string()) } else { error }
}

/// The site of a model that is loaded alone, with the RAM its options name.
fn alone(options: &LoadOptions) -> Site {
    Site {
        beside: false,
        ram: options.ram,
        named_ram: options.ram,
        ram_is_rest: false,
        shared: None,
    }
}

pub(crate) fn refuse(message: impl Into<String>) -> LoadError {
    LoadError::Options(message.into())
}

/// The architectures of [`MODEL_ARCHITECTURES`] as one line, for the refusal of an unknown one.
fn architecture_names() -> String {
    architectures().collect::<Vec<_>>().join(", ")
}

/// An error of the model as the load reports it.
fn model_error(e: impl ToString) -> LoadError {
    LoadError::Model(e.to_string())
}

/// A model on the devices, being served.
pub struct Loaded {
    runtime: Arc<Runtime>,
    name: String,
    held: Vec<Held>,
    /// The most RAM the engine may use, or what it takes of a limit it shares.
    ram: u64,
    /// Of `ram`, the ordinary memory the engine holds outside its page-locked books
    /// ([`Unit::ordinary`]).
    ordinary: u64,
    /// What every device had free when the model was on it, after the load.
    free_loaded: Vec<u64>,
    /// What says when the parts of the model that hold memory beside the runtime have been
    /// dropped, by name ([`Loaded::waiting_for`]).
    gone: Vec<(&'static str, DropWatch)>,
    /// What it drafts with, and what its load left out ([`drafters::load`]).
    drafting: crate::models::Drafting,
    /// Its engine's page-locked limit, booked on the host heaps of its Vulkan devices until
    /// the model is gone (`host_heap::Booking`).
    booking: Option<host_heap::Booking>,
}

/// How long an unload waits, after the runtime's last handle has gone, for what of the model
/// other threads still hold ([`Loaded::waiting_for`]): its memory comes back when they let go,
/// which takes the length of a look of the watch over the machine's memory, and freeing the
/// tier of experts on their thread.
const MEMORY_PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);

/// What an unload gave back.
#[derive(Debug, Clone, PartialEq)]
pub struct Released {
    /// For every device the model was on: its number, what the model had
    /// taken of it by the device's own report (free before the load less
    /// free after it), and what the device reported as free before and
    /// after the unload.
    pub devices: Vec<DeviceRelease>,
    /// The memory of the process that is in RAM (`VmRSS`), before and after.
    pub rss: Option<(u64, u64)>,
    pub seconds: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRelease {
    pub ordinal: u32,
    pub taken: u64,
    pub free_before: u64,
    pub free_after: u64,
}

/// The bytes of the process that are in RAM, as Linux reports them.
fn resident() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:"))?;
    line.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?.checked_mul(1024)
}

impl std::fmt::Debug for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded").field("name", &self.name).finish_non_exhaustive()
    }
}

/// The devices of `held` the watch over the devices' memory holds while the model is served, and
/// releases at its unload: the CUDA devices, since it reads NVML and counts them by their CUDA
/// ordinal (a Vulkan device's index would hit a CUDA device's count).
fn watched(held: &[Held]) -> impl Iterator<Item = &Held> {
    held.iter().filter(|h| h.device.cuda().is_some())
}

impl Loaded {
    pub(crate) fn new(
        runtime: Runtime,
        name: String,
        held: Vec<Held>,
        (ram, ordinary): (u64, u64),
    ) -> Self {
        let free_loaded =
            held.iter().map(|h| h.device.mem_info().map_or(h.free, |memory| memory.free)).collect();
        // While the model is served, the watch over the devices' memory looks
        // at its devices: the expert slots give way when other programs need
        // the memory, and the log says when nothing can.
        let watch = ares_runtime::vram::VramWatch::system();
        watch.on_log(Arc::new(|line| tracing::warn!("{line}")));
        for h in watched(&held) {
            watch.hold(h.device.info());
        }
        Self {
            runtime: Arc::new(runtime),
            name,
            held,
            ram,
            ordinary,
            free_loaded,
            gone: Vec::new(),
            drafting: crate::models::Drafting::default(),
            booking: None,
        }
    }

    /// The model with its engine's page-locked limit booked on the host heaps of its Vulkan
    /// devices (`host_heap::Booking::of`): the next load's cap counts it while this one is
    /// loaded.
    pub(crate) fn booking(mut self, booking: Option<host_heap::Booking>) -> Self {
        self.booking = booking;
        self
    }

    /// The unload waits for these, by name, before it counts what came back: parts of the model
    /// that hold memory and that other threads can hold a moment longer than the runtime
    /// (`Qwen4Exp::gone`).
    pub(crate) fn waiting_for(mut self, gone: Vec<(&'static str, DropWatch)>) -> Self {
        self.gone = gone;
        self
    }

    /// What the model drafts with, and what its load left out.
    pub fn drafting(&self) -> &crate::models::Drafting {
        &self.drafting
    }

    /// The model with what it drafts with and what its load left out ([`drafters::load`]).
    pub(crate) fn with_drafting(mut self, drafting: crate::models::Drafting) -> Self {
        self.drafting = drafting;
        self
    }

    /// The engine to serve.
    pub fn engine(&self) -> Arc<dyn Engine> {
        self.runtime.clone()
    }

    /// The name the model is served under.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Ends every request that still runs, joins the conductor and the device
    /// threads, and gives the devices back. Returns when all of that is done,
    /// with what the devices report: the log says for every device what came
    /// back, and warns when it is less than the model took.
    pub fn unload(self) -> Released {
        let begun = Instant::now();
        let rss_before = resident();
        let free_before: Vec<_> = self.held.iter().map(|h| h.device.mem_info().ok()).collect();
        self.runtime.shutdown();
        let running = self.runtime.is_running();
        let here = std::thread::current().name().unwrap_or("unnamed").to_owned();
        // The device threads have ended and dropped what they held. A model
        // that holds device memory of its own (the slots of experts) frees it
        // with the runtime, whose last handle this is once the requests that
        // ended have let go of theirs.
        let Self { mut runtime, held, name, free_loaded, gone, booking, .. } = self;
        // The page-locked buffers of a prompt cache keep the devices' contexts open until they are
        // written.
        let late_writer = LateWriters::busy();
        let patience = Instant::now();
        let runtime = loop {
            match Arc::try_unwrap(runtime) {
                Ok(runtime) => break Some(runtime),
                Err(shared) if patience.elapsed() > std::time::Duration::from_secs(5) => {
                    tracing::warn!(
                        model = %name,
                        handles = Arc::strong_count(&shared),
                        "requests still hold the engine: what the model itself holds is freed \
                         when they let go"
                    );
                    drop(shared);
                    break None;
                }
                Err(shared) => {
                    runtime = shared;
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
        };
        // What another thread held is freed there when it lets go: the memory is counted after
        // that. Nothing to wait for when the engine's last handle did not go: requests that still
        // hold it (they said so above), or a conductor left in a step that never ended, which
        // keeps its devices' threads and what they hold until the process ends.
        let last = runtime.is_some() && !running;
        drop(runtime);
        let went = Instant::now();
        for (what, watch) in gone.iter().filter(|_| last) {
            let patience = MEMORY_PATIENCE.saturating_sub(went.elapsed());
            match watch.wait(patience) {
                Some(dropped) => tracing::info!(
                    model = %name,
                    "{what} went on thread {}{}, {:.0} ms after the engine's last handle",
                    dropped.thread,
                    if dropped.thread == here { " (the unload's own)" } else { "" },
                    dropped.at.saturating_duration_since(went).as_secs_f64() * 1e3,
                ),
                None => tracing::warn!(
                    model = %name,
                    "{what} is still held {:.0} s after the engine's last handle went: its memory \
                     comes back when the thread that holds it lets go",
                    went.elapsed().as_secs_f64()
                ),
            }
        }
        let mut devices = Vec::new();
        let mut checks = Vec::new();
        for ((held, before), loaded) in held.iter().zip(free_before).zip(free_loaded) {
            let info = held.device.info();
            match (before, held.device.mem_info()) {
                (Some(before), Ok(after)) => {
                    let release = DeviceRelease {
                        ordinal: info.ordinal,
                        taken: held.free.saturating_sub(loaded),
                        free_before: before.free,
                        free_after: after.free,
                    };
                    let back = release.free_after.saturating_sub(release.free_before);
                    tracing::info!(
                        "device {} ({}): {} released of the {} the model took, {} free{}",
                        info.ordinal,
                        info.name,
                        Bytes(back),
                        Bytes(release.taken),
                        Bytes(after.free),
                        match late_writer {
                            true =>
                                "; a prompt cache is still being written, which keeps its context",
                            false => "",
                        },
                    );
                    checks.push((
                        info.ordinal,
                        info.pci,
                        held.own,
                        release.taken.saturating_sub(back),
                    ));
                    devices.push(release);
                }
                (_, Err(error)) => tracing::warn!("device {}: {error}", info.ordinal),
                (None, _) => {}
            }
        }
        let watch = ares_runtime::vram::VramWatch::system();
        for h in watched(&held) {
            watch.release(h.device.ordinal());
        }
        // These handles go last; a device no other model is on closes with
        // its driver context.
        drop(held);
        // The engine's page-locked memory is gone with them: the next load's cap no longer
        // counts it.
        drop(booking);
        // Allocation granularity aside, all of it comes back: what the process holds is what
        // it held before the load, by NVML's count (the expert slots gave and took VRAM while
        // the model ran), or by what the device has free without it. NVML counts after the
        // handles have gone: the driver keeps the memory of CUDA graph instances in a pool of
        // the context's until the context closes (`docs/dev/architecture/overview.md`).
        for (ordinal, pci, own, fallback) in checks {
            let kept = match (own, ares_cuda::device_use(pci)) {
                (Some(before), Ok(now)) => now.own.saturating_sub(before),
                _ => fallback,
            };
            if kept > 16 * MIB && !late_writer {
                tracing::warn!(
                    "device {ordinal}: {} of what the model took did not come back",
                    Bytes(kept)
                );
            }
        }
        // What the threads of the engine freed stays in the allocator's arenas (glibc keeps a heap of
        // 64 MiB per thread that allocated, and gives back only the free top of each), held until
        // the next load uses it again; under llama-swap's swaps it is memory another model or
        // program does not get, so the allocator gives it back here. Measured on the RTX 4070 with
        // the 35B (`docs/dev/experiments/qwen4-35b.md`, "What an unload leaves in RAM"): it grows
        // with the longest prompt, not from load to load: 0.57 to 0.67 GiB after prompts of 30k
        // and 121k tokens, 2.41 and 2.62 GiB after one of 221k at 1M context (two loads), as the
        // 2.25 GiB an RTX 4080 machine kept after two of 256k (not measured there); with the trim
        // 58 to 80 MiB stay. The log line below says what the trim gave back.
        let untrimmed = resident();
        #[cfg(target_env = "gnu")]
        // SAFETY: malloc_trim only walks the allocator's own arenas, under their locks.
        unsafe {
            libc::malloc_trim(0);
        }
        let rss = rss_before.zip(resident());
        let seconds = begun.elapsed().as_secs_f64();
        tracing::info!(
            model = %name,
            running,
            "the engine has stopped in {:.0} ms: threads joined, devices released{}",
            seconds * 1e3,
            match (rss, untrimmed) {
                (Some((before, after)), Some(untrimmed)) => format!(
                    ", {} of the process in RAM ({} before; the allocator gave back {} of what \
                     the engine's threads freed)",
                    Bytes(after),
                    Bytes(before),
                    Bytes(untrimmed.saturating_sub(after))
                ),
                (Some((before, after)), None) =>
                    format!(", {} of the process in RAM ({} before)", Bytes(after), Bytes(before)),
                _ => String::new(),
            }
        );
        Released { devices, rss, seconds }
    }
}

impl Unit for Loaded {
    fn engine(&self) -> Arc<dyn Engine> {
        self.runtime.clone()
    }

    fn ram(&self) -> u64 {
        self.ram
    }

    fn ordinary(&self) -> u64 {
        self.ordinary
    }

    fn drafting(&self) -> crate::models::Drafting {
        self.drafting.clone()
    }

    fn unload(self: Box<Self>) {
        Loaded::unload(*self);
    }
}

/// Loads models onto the devices: the server's [`Loader`]. Once the server
/// stops ([`Loader::stop`]), a load that runs fills the tiers of experts no
/// further and ends with what its devices hold, which the stop then unloads;
/// a download that runs ends and keeps what it has.
///
/// Only a loader that was handed a [`Hub`] can fetch
/// ([`DeviceLoader::fetching`]): the server's, and `ares setup`'s. The default
/// one has none, so a load of the self-check, a test or an example never uses
/// the network; a model by name that is not there is refused by name. Nor does
/// the default one write drafters smaller or choose among them: it uses what a
/// server kept.
#[derive(Debug, Default, Clone)]
pub struct DeviceLoader {
    stop: Arc<AtomicBool>,
    hub: Option<Hub>,
    drafters: drafters::Mode,
    /// A drafter nobody named is waited for as one that was ([`DeviceLoader::patient`]).
    patient: bool,
}

impl DeviceLoader {
    /// A loader that fetches from `hub` what a model by name needs.
    pub fn fetching(hub: Hub) -> Self {
        Self {
            stop: Arc::default(),
            hub: Some(hub),
            drafters: drafters::Mode::Decide,
            patient: false,
        }
    }

    /// The same for whoever watches the downloads and has nothing served meanwhile (`ares setup`): a
    /// drafter nobody named is fetched however long that takes.
    pub fn patient(self) -> Self {
        Self { patient: true, ..self }
    }
}

impl Loader for DeviceLoader {
    fn load(
        &self,
        preset: &crate::preset::Preset,
        site: &Site,
    ) -> Result<Box<dyn Unit>, LoadFailure> {
        let mut options = preset.options.load.clone();
        // What is kept of the drafters is for the RAM that was named; each load has what the
        // other models leave of it.
        options.ram = site.named_ram;
        // Here for the choice of the drafters, which reads files and devices before a load does.
        let free = wait_for_late_writers(&self.stop);
        let loaded = free.and_then(|()| crate::names::resolve(&options)).and_then(|options| {
            let mut one = |options: &LoadOptions| {
                let options = LoadOptions { ram: site.ram, ..options.clone() };
                load_until(&options, site, &self.stop)
            };
            // Read when the devices are free of the load before.
            let rooms = |options: &LoadOptions| {
                let _ = wait_for_late_writers(&self.stop);
                vram::rooms(options)
            };
            drafters::load(&options, self.drafters, site.beside, &self.stop, &rooms, &mut one)
        });
        match loaded {
            Ok(loaded) => {
                log_end(&loaded, &self.stop);
                Ok(Box::new(loaded))
            }
            // A kernel of the load (a measurement, the experts' upload) left an
            // error the driver keeps for the whole process: no load can
            // succeed here again (#236).
            Err(error) if ares_cuda::devices_lost().is_some() => {
                Err(LoadFailure::DevicesLost(error.to_string()))
            }
            Err(LoadError::NoRoom(why)) => Err(LoadFailure::NoRoom(why)),
            Err(error) => Err(LoadFailure::Failed(error.to_string())),
        }
    }

    fn fetches(&self, preset: &crate::preset::Preset, ram: Option<u64>) -> Option<String> {
        self.hub.as_ref()?;
        let options = LoadOptions { ram, ..preset.options.load.clone() };
        crate::names::missing(&options).or_else(|| drafters::missing(&options))
    }

    fn fetch(&self, preset: &crate::preset::Preset, ram: Option<u64>) -> Result<(), LoadFailure> {
        let Some(hub) = &self.hub else { return Ok(()) };
        let options = LoadOptions { ram, ..preset.options.load.clone() };
        let survey = |options: &LoadOptions, dir: &std::path::Path| {
            crate::recommend::Machine::survey(options, Some(dir))
        };
        fetch::fetch(hub, &options, &survey, self.patient, &self.stop)
            .map_err(|error| LoadFailure::Failed(error.to_string()))
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// The engines of the models that share the server's limit lock no more than `room`
    /// together; engines with parts of their own are outside it.
    fn share_room(&self, room: Option<u64>) {
        ram::machine().set_cap(room);
    }
}

/// What a load of a model that is not there would come to: the planner over a
/// header ([`Gguf::hollow`]) and over facts of devices that are not open.
pub(crate) mod outlook {
    use ares_gguf::Gguf;

    use super::{DeviceFacts, LoadError, LoadOptions, dense, qwen4exp};

    pub(crate) use super::dense::Outlook as Dense;
    pub(crate) use super::qwen4exp::Outlook as Experts;

    /// A dense model.
    pub(crate) fn dense(
        gguf: &Gguf,
        options: &LoadOptions,
        devices: &[DeviceFacts],
        backend: crate::plan::Backend,
    ) -> Result<Dense, LoadError> {
        if gguf.architecture() == Some(ares_model::muse_glimmer::config::ARCHITECTURE) {
            return dense::outlook::<ares_model::muse_glimmer::Architecture>(
                gguf,
                options,
                devices,
                backend,
                &dense::MUSEGLIMMER,
            );
        }
        match super::dense_qwen4(gguf)? {
            true => dense::outlook::<ares_model::qwen4exp::Architecture>(
                gguf,
                options,
                devices,
                backend,
                &dense::QWEN4_DENSE,
            ),
            false => dense::outlook::<ares_model::qwen35::Architecture>(
                gguf,
                options,
                devices,
                backend,
                &dense::QWEN35,
            ),
        }
    }

    /// A mixture of experts.
    pub(crate) fn experts(
        gguf: &Gguf,
        options: &LoadOptions,
        devices: &[DeviceFacts],
        peers: bool,
        drafter_bytes: u64,
        dflash_layers: &[u32],
        backend: crate::plan::Backend,
    ) -> Result<Experts, LoadError> {
        qwen4exp::outlook(gguf, options, devices, peers, drafter_bytes, dflash_layers, backend)
    }

    /// What the MTP block of the mixture of `gguf` keeps on its device besides its own tensors.
    pub(crate) fn drafter_rows(gguf: &Gguf) -> u64 {
        qwen4exp::drafter_rows(gguf)
    }

    /// What a DFlash drafter of `file_bytes` that reads `layers` takes of the head's device beside
    /// the mixture of `gguf`.
    pub(crate) fn dflash_bytes(
        gguf: &Gguf,
        options: &LoadOptions,
        file_bytes: u64,
        layers: &[u32],
    ) -> Result<u64, LoadError> {
        qwen4exp::dflash_bytes(gguf, options, file_bytes, layers)
    }

    /// Refuses what `options` ask of the model of `gguf` that no load would do; `promised`: a
    /// drafter takes part that is not there yet.
    pub(crate) fn check(
        gguf: &Gguf,
        options: &LoadOptions,
        promised: bool,
    ) -> Result<(), LoadError> {
        match gguf.architecture() {
            Some(ares_model::qwen35::config::ARCHITECTURE) => {
                dense::check::<ares_model::qwen35::Architecture>(
                    gguf,
                    options,
                    promised,
                    &dense::QWEN35,
                )
            }
            Some(ares_model::muse_glimmer::config::ARCHITECTURE) => {
                dense::check::<ares_model::muse_glimmer::Architecture>(
                    gguf,
                    options,
                    promised,
                    &dense::MUSEGLIMMER,
                )
            }
            Some(ares_model::qwen4exp::config::ARCHITECTURE) if super::dense_qwen4(gguf)? => {
                dense::check::<ares_model::qwen4exp::Architecture>(
                    gguf,
                    options,
                    promised,
                    &dense::QWEN4_DENSE,
                )
            }
            Some(ares_model::qwen4exp::config::ARCHITECTURE) => {
                qwen4exp::check(gguf, options, promised)
            }
            // The load says which architectures there are.
            _ => Ok(()),
        }
    }
}

/// Loads the model of `options` and starts the runtime over it. Takes as
/// long as the weights take to reach the devices; call it from a thread that
/// may block.
pub fn load(options: &LoadOptions) -> Result<Loaded, LoadError> {
    load_at(options, &alone(options))
}

/// What a model is, read from its file and its options without loading it:
/// for `/props` of a model that is not loaded.
#[derive(Debug, Clone)]
pub(crate) struct Described {
    /// The chat template in effect (the file's, or `--chat-template-file`).
    pub chat_template: Option<String>,
    /// What the template declares, with the model's chat variables.
    pub format: ares_api::ChatFormat,
    /// The context its options name (`--context`), else the longest the
    /// model file declares; a load decides what fits the devices.
    pub context_length: Option<u32>,
}

/// Reads [`Described`] for the model of `options`: the file's metadata and
/// its tokenizer, no tensor. Call it where waiting is allowed.
pub(crate) fn read_described(options: &LoadOptions) -> Result<Described, LoadError> {
    let options = &crate::names::resolve(options)?;
    let gguf = open(options)?;
    let architecture = gguf.architecture().ok_or(LoadError::NoArchitecture)?.to_owned();
    let tokenizer =
        ares_tokenizer::Tokenizer::from_gguf(&gguf).map_err(|e| LoadError::Model(e.to_string()))?;
    let (chat, chat_template) = chat_options(options, &tokenizer)?;
    let format = ares_model::chat::chat_format(&tokenizer, &chat);
    let file =
        gguf.u64(&format!("{architecture}.context_length")).and_then(|n| u32::try_from(n).ok());
    Ok(Described { chat_template, format, context_length: options.context.or(file) })
}

/// What `ares --check-preset` asks of one model: everything a load refuses before it touches a
/// device and reads a tensor, from the file's metadata and the options alone. The file opens, its
/// architecture is one that runs, its configuration is read strictly (a key this build does not
/// know is refused), its tokenizer and chat template are read, and the options hold together
/// with what the file has: its drafters, the projector, the draft vocabulary, the split and the
/// formats of K and V. Nothing is loaded, no device is opened and nothing is fetched: a model by
/// name that is not downloaded yet is the load's to fetch, and has nothing here to check.
pub fn check_model(options: &LoadOptions) -> Result<(), LoadError> {
    if crate::names::missing(options).is_some() {
        return Ok(());
    }
    let options = &crate::names::resolve(options)?;
    let gguf = open(options)?;
    let architecture = gguf.architecture().ok_or(LoadError::NoArchitecture)?.to_owned();
    if architecture == host::ARCHITECTURE {
        return Ok(());
    }
    if !is_implemented(&architecture) {
        return Err(LoadError::Architecture(architecture));
    }
    check_ngram_table(&gguf, options, &architecture)?;
    let tokenizer =
        ares_tokenizer::Tokenizer::from_gguf(&gguf).map_err(|e| LoadError::Model(e.to_string()))?;
    chat_options(options, &tokenizer)?;
    files::lora_check(&gguf, options)?;
    drafters::check(&gguf, options)
}

/// [`load`] at `site`: next to other models of this server, a model that
/// finds too little room is not loaded with what there is but refused with
/// [`LoadError::NoRoom`], before its weights are read, so that one of the
/// others can be unloaded for it.
pub fn load_at(options: &LoadOptions, site: &Site) -> Result<Loaded, LoadError> {
    load_until(options, site, &Arc::default())
}

/// [`load_at`], cut short once `stop` is set: the tiers of experts are filled
/// no further.
fn load_until(
    options: &LoadOptions,
    site: &Site,
    stop: &Arc<AtomicBool>,
) -> Result<Loaded, LoadError> {
    let begun = Instant::now();
    let options = &crate::names::resolve(options)?;
    // Before anything is planned: what the last model's prompt cache still holds is free then.
    wait_for_late_writers(stop)?;
    let gguf = open(options)?;
    debug_assert!(!gguf.is_hollow(), "a model opened from its file");
    crate::progress::total(gguf.file_size());
    let architecture = gguf.architecture().map(str::to_owned);
    tracing::info!(
        path = %options.model.display(),
        architecture = architecture.as_deref().unwrap_or("(none declared)"),
        size = %Bytes(gguf.file_size()),
        parts = gguf.n_parts(),
        tensors = gguf.tensors().len(),
        "opened the model file"
    );
    let architecture = architecture.ok_or(LoadError::NoArchitecture)?;
    log_model(&gguf, options, &architecture);
    check_ngram_table(&gguf, options, &architecture)?;
    // Planned against what the loaded models hold: their tiers of experts make room first.
    let _holds = make_room_beside(options);
    if architecture == host::ARCHITECTURE {
        return host::load(options, begun);
    }
    let model = MODEL_ARCHITECTURES
        .iter()
        .find(|model| model.name == architecture)
        .ok_or(LoadError::Architecture(architecture))?;
    (model.load)(gguf, options, site, stop, begun)
}

/// Waits until the prompt caches of the models before are on the drive. Refuses the load when
/// `stop` is set meanwhile.
fn wait_for_late_writers(stop: &AtomicBool) -> Result<(), LoadError> {
    if LateWriters::busy() {
        crate::tell!("waiting until the prompt cache of the model before is written");
        let ended = LateWriters::finish(|| stop.load(Ordering::Acquire));
        if !ended && stop.load(Ordering::Acquire) {
            return Err(refuse("stopped before the model was loaded"));
        }
    }
    Ok(())
}

/// The end of the load of `loaded` for people: what drafts, and whether a `stop` came meanwhile.
fn log_end(loaded: &Loaded, stop: &AtomicBool) {
    let active = &loaded.drafting.active;
    let none = "none: every token is computed one by one".to_owned();
    fact("Drafter", if active.is_empty() { none } else { active.join(" and ") });
    if stop.load(Ordering::Acquire) {
        crate::progress::stopped();
    }
}

/// The model's line for people: its file, its size and what it is.
fn log_model(gguf: &Gguf, options: &LoadOptions, architecture: &str) {
    let number = |key: &str| gguf.u64(&format!("{architecture}.{key}"));
    let experts = number("expert_count").filter(|count| *count > 0);
    let kind = experts.map_or("all of it on the GPU".to_owned(), |count| {
        format!(
            "mixture of {count} experts a layer, {} used",
            number("expert_used_count").unwrap_or(0)
        )
    });
    let name = options.model.file_stem().unwrap_or_default().to_string_lossy();
    let name = crate::say::name(&name);
    let trained = number("context_length")
        .map_or(String::new(), |trained| format!(", trained for a context of {trained} tokens"));
    fact("Model", format_args!("{name}, {}, {kind}{trained}", Bytes(gguf.file_size())));
}

/// Whether the log's `target` is that of one load, not of the choice among several
/// ([`drafters`]).
pub(crate) fn of_one_load(target: &str) -> bool {
    target.starts_with(module_path!()) && !target.starts_with(concat!(module_path!(), "::drafters"))
}

/// Loads a `qwen35` model on the dense pipeline.
fn load_qwen35(
    gguf: Gguf,
    options: &LoadOptions,
    site: &Site,
    _stop: &Arc<AtomicBool>,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    dense::load::<ares_model::qwen35::Architecture>(gguf, options, site, begun, &dense::QWEN35)
}

/// Loads a `muse-glimmer` model on the dense pipeline.
fn load_muse_glimmer(
    gguf: Gguf,
    options: &LoadOptions,
    site: &Site,
    _stop: &Arc<AtomicBool>,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    dense::load::<ares_model::muse_glimmer::Architecture>(
        gguf,
        options,
        site,
        begun,
        &dense::MUSEGLIMMER,
    )
}

/// Loads a `qwen4exp` model: a file whose layers have no experts goes to the dense pipeline, by
/// the file; the others to the mixture pipeline.
fn load_qwen4exp(
    gguf: Gguf,
    options: &LoadOptions,
    site: &Site,
    stop: &Arc<AtomicBool>,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    if dense_qwen4(&gguf)? {
        tracing::info!("load: a qwen4exp file without experts, on the dense pipeline");
        return dense::load::<ares_model::qwen4exp::Architecture>(
            gguf,
            options,
            site,
            begun,
            &dense::QWEN4_DENSE,
        );
    }
    qwen4exp::load(gguf, options, site, stop, begun)
}

/// How long a load waits for the loaded models' tiers of experts to make room on a device.
const ROOM_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// A load beside loaded models is planned against what they hold (#120's first step): on every
/// CUDA device the load may use (`--devices`, or all), the tiers of experts of the loaded
/// mixtures give up what they hold above their hot sets (`ares_runtime::expert_store`'s pool),
/// between their steps, the coldest experts first, and the load plans against what the device
/// then has free. The holds keep them from taking it back until they are dropped, at the end
/// of the load; then the pool divides the device among the tiers again, by the models' hot sets
/// and their steps. Vulkan devices have no elastic tiers.
fn make_room_beside(options: &LoadOptions) -> Vec<ares_runtime::vram::RoomHold> {
    use ares_runtime::expert_store::{ExpertPool, Place};
    let pool = ExpertPool::system();
    if pool.models() == 0 || options.backend == Some(crate::plan::Backend::Vulkan) {
        return Vec::new();
    }
    let ordinals: Vec<u32> = match &options.devices {
        Some(devices) => devices.clone(),
        None => ares_cuda::devices()
            .map_or_else(|_| Vec::new(), |d| d.iter().map(|i| i.ordinal).collect()),
    };
    let watch = ares_runtime::vram::VramWatch::system();
    let mut holds = Vec::new();
    for ordinal in ordinals {
        let place = Place::Device(ordinal);
        let above = pool.above_floors(place);
        if above == 0 {
            continue;
        }
        let keep = pool.held(place).saturating_sub(above);
        let begun = Instant::now();
        let (hold, gave) = watch.make_room(ordinal, keep, ROOM_WAIT);
        tracing::info!(
            "plan: the tiers of experts of the loaded models gave {} of CUDA{ordinal} for this \
             load in {:.1} s (they keep their hot sets, {}); the load is planned against what is \
             free then",
            Bytes(gave),
            begun.elapsed().as_secs_f64(),
            Bytes(keep),
        );
        holds.push(hold);
    }
    holds
}

/// Refuses `--ngram-table` for a model that has no n-gram table to replace: a file of another
/// architecture, or a `qwen4exp` one without the n-gram block (the table would be read by no one).
fn check_ngram_table(
    gguf: &Gguf,
    options: &LoadOptions,
    architecture: &str,
) -> Result<(), LoadError> {
    let Some(table) = &options.ngram_table else { return Ok(()) };
    let named = match table {
        crate::plan::NgramTable::File(file) => format!("--ngram-table {}", file.display()),
        crate::plan::NgramTable::Type(ty) => format!("--ngram-table {ty}"),
    };
    let config = match architecture == ares_model::qwen4exp::config::ARCHITECTURE {
        true => Some(ares_model::qwen4exp::Config::from_gguf(gguf).map_err(model_error)?),
        false => None,
    };
    if let Some(ngram) = config.as_ref().and_then(|config| config.ngram.as_ref()) {
        let file = gguf.replacing().map_or(options.model.clone(), Path::to_path_buf);
        tracing::info!(
            "the n-gram table is read from {}: {} rows of {} values as {}, in place of the \
             model's own",
            file.display(),
            ngram.table_rows,
            ngram.row_dim,
            ngram.table_type
        );
        return Ok(());
    }
    Err(refuse(format!(
        "{named}: this model has no n-gram table to replace (the {architecture} file {} has no \
         n-gram block; Qwen4 35B-A3B has one)",
        options.model.display()
    )))
}

/// Whether `gguf` is a `qwen4exp` file whose layers have no experts: the dense pipeline's
/// (Q8 of `docs/dev/architecture/pipelines.md`), decided by the file, never by its name.
fn dense_qwen4(gguf: &Gguf) -> Result<bool, LoadError> {
    if gguf.architecture() != Some(ares_model::qwen4exp::config::ARCHITECTURE) {
        return Ok(false);
    }
    Ok(ares_model::qwen4exp::Config::from_gguf(gguf).map_err(model_error)?.is_dense())
}

/// Opens the model file of `options`; one that is not there may have been meant as a model by name.
fn open(options: &LoadOptions) -> Result<Gguf, LoadError> {
    match options.open_model() {
        Err(error) if !options.model.exists() => Err(refuse(format!(
            "cannot open the model: {error} (the models by name are {})",
            ares_hub::table::names()
        ))),
        opened => Ok(opened?),
    }
}

pub(crate) fn join<T: ToString>(items: impl IntoIterator<Item = T>, with: &str) -> String {
    items.into_iter().map(|item| item.to_string()).collect::<Vec<_>>().join(with)
}

fn shares_text(shares: &[f64]) -> String {
    join(shares.iter().map(|share| format!("{share:.3}")), " / ")
}

/// The plan's line of the context: `context` tokens (`why`) in `pages` pages
/// for `parallel` sequences, of which a request holds at most `longest`, or
/// what `--max-request-context` allows where that is less, as the engine holds
/// a request to it.
fn log_context(
    options: &LoadOptions,
    context: u32,
    why: &str,
    pages: u32,
    longest: u32,
    parallel: u32,
) {
    let longest = options.max_request_context.map_or(longest, |most| longest.min(most));
    let s = if parallel == 1 { "" } else { "s" };
    fact(
        "Context",
        format_args!(
            "{context} tokens for {parallel} request{s} at once, at most {longest} for one"
        ),
    );
    tracing::info!(
        event = "load_context",
        context_tokens = context,
        pages,
        request_max_tokens = longest,
        parallel,
        "plan: context of {context} tokens for all sequences together ({why}), {pages} pages; a \
         request holds at most {longest} tokens; {parallel} sequence{} at once ({})",
        if parallel == 1 { "" } else { "s" },
        if options.parallel.is_some() { "as asked" } else { "the default" },
    );
}

/// The lines `log` writes in the JSON log, as `--log-format json` writes them: each line's
/// `fields` hold its figures beside the text.
#[cfg(test)]
pub(crate) fn json_lines(log: impl FnOnce()) -> Vec<serde_json::Value> {
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Lines(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let lines = Lines::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, log);
    let text = String::from_utf8(lines.0.lock().unwrap().clone()).unwrap();
    text.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
}

/// The longest sequence a model whose file gives the context `trained` is served with
/// (`ares_model::yarn::served_context`, #344): what the file's own scaling `file` reaches; or,
/// when `--max-request-context` lets one request hold more (up to `--context`) and a load may
/// scale the model's positions (`scalable`), the file's context times YaRN's factor; else the
/// file's context. `--context` alone never turns YaRN on: it is the pool of all sequences.
/// Silent: a load says it with [`log_rope`], an outlook does not.
fn served_context(
    options: &LoadOptions,
    trained: u32,
    file: Option<ares_model::yarn::Yarn>,
    scalable: bool,
) -> u32 {
    let wanted = options
        .max_request_context
        .map_or(trained, |most| options.context.unwrap_or(trained).min(most));
    ares_model::yarn::served_context(trained, file, scalable, wanted)
}

/// The load's lines on the rotation of a model whose file gives the context `trained`, served
/// up to `served` ([`served_context`]): a warning when the load scales its positions by YaRN,
/// and a note when `--context` passes the trained context with no `--max-request-context`.
fn log_rope(
    options: &LoadOptions,
    trained: u32,
    file: Option<ares_model::yarn::Yarn>,
    scalable: bool,
    served: u32,
) {
    if let Some(file) = file {
        if served > trained {
            tracing::info!(
                "rope: the file scales its positions by YaRN, factor {}, from {} tokens: a \
                 request may hold up to {served} tokens",
                file.factor,
                file.original_context
            );
        }
        return;
    }
    if served > trained {
        tracing::warn!(
            "rope: --max-request-context lets one request hold more than the {trained} tokens \
             the model was trained for: its positions are scaled by YaRN, factor {}, up to \
             {served} tokens, which changes every reply a little (a --max-request-context of \
             {trained} or less keeps them unscaled)",
            served / trained
        );
    } else if scalable
        && options.max_request_context.is_none()
        && options.context.is_some_and(|context| context > trained)
    {
        tracing::info!(
            "rope: --context is the pool of all sequences: one request holds at most the \
             {trained} tokens the model was trained for (--max-request-context raises that, \
             with YaRN)"
        );
    }
}

/// The line for people of the formats of K and V.
fn log_formats((k, v): (ares_cuda::CacheFormat, ares_cuda::CacheFormat)) {
    let (k, v) = (crate::plan::format_name(k), crate::plan::format_name(v));
    match k == v {
        true => fact("K and V", format_args!("in {k}")),
        false => fact("K and V", format_args!("K in {k}, V in {v}")),
    }
}

/// The load's last line of the context, for a model whose sequence state is all in VRAM.
fn log_all_in_vram(context: u32) {
    tracing::info!("context: {context} tokens of sequence state, all of it in VRAM");
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use ares_runtime::DropLatch;

    use super::*;

    /// YaRN by load (#344): only `--max-request-context` lets one request hold more than the
    /// trained context, up to `--context`, and then the cap rises by the next power of two;
    /// `--context` alone is the pool of all sequences and keeps it, as does a file that scales
    /// itself.
    #[test]
    fn a_request_past_the_trained_context_is_served_under_yarn() {
        let trained = 262_144;
        let served = |context: Option<u32>, most: Option<u32>, file: bool| {
            let options = LoadOptions {
                context,
                max_request_context: most,
                ..LoadOptions::new("model.gguf")
            };
            let file = file.then(|| ares_model::yarn::Yarn::new(4.0, 65_536));
            served_context(&options, trained, file, true)
        };
        assert_eq!(served(None, None, false), trained);
        assert_eq!(served(Some(100_000), None, false), trained);
        // The pool alone: four sequences of the trained context are not one of four times it.
        assert_eq!(served(Some(1 << 20), None, false), trained);
        assert_eq!(served(Some(400_000), None, false), trained);
        // A bound past the trained context, within the pool.
        assert_eq!(served(Some(1 << 20), Some(1 << 20), false), 1 << 20);
        assert_eq!(served(Some(400_000), Some(1 << 20), false), 524_288);
        assert_eq!(served(Some(1 << 20), Some(300_000), false), 524_288);
        assert_eq!(served(Some(1 << 20), Some(trained), false), trained);
        // A bound without a pool named holds no more than the trained context.
        assert_eq!(served(None, Some(1 << 20), false), trained);
        // A file's own scaling (4 times 65 536) keeps the file's context.
        assert_eq!(served(Some(1 << 20), Some(1 << 20), true), trained);
        // A model whose rotated layers are all windowed is never scaled at load.
        let options = LoadOptions {
            context: Some(1 << 21),
            max_request_context: Some(1 << 21),
            ..LoadOptions::new("model.gguf")
        };
        assert_eq!(served_context(&options, trained, None, false), trained);
    }

    /// Memory of a model that another thread holds a moment after the runtime's last handle:
    /// set to freed by its drop, before its latch says it is gone.
    struct Tier {
        freed: Arc<Mutex<Option<Instant>>>,
        gone: DropLatch,
    }

    impl Drop for Tier {
        fn drop(&mut self) {
            *self.freed.lock().unwrap() = Some(Instant::now());
        }
    }

    /// GitHub issue #157: the unload counts what came back only once what another thread held
    /// of the model (the watch of the machine's memory, for one of its looks) is freed there.
    #[test]
    fn an_unload_returns_after_what_another_thread_held_is_freed() {
        let options = LoadOptions::new("host.gguf");
        let loaded = host::load(&options, Instant::now()).expect("the host's model starts");
        let freed = Arc::new(Mutex::new(None));
        let tier = Arc::new(Tier { freed: freed.clone(), gone: DropLatch::new() });
        let loaded = loaded.waiting_for(vec![("the tiers of experts", tier.gone.watch())]);
        let holder = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            drop(tier);
        });
        let begun = Instant::now();
        loaded.unload();
        let returned = Instant::now();
        let freed = freed.lock().unwrap().expect("the tier was freed before the unload returned");
        assert!(freed <= returned);
        assert!(returned - begun >= Duration::from_millis(250), "{:?}", returned - begun);
        holder.join().unwrap();
    }

    /// When a request still holds the engine past the unload's patience for requests, what the
    /// model holds cannot go before it lets go: the unload does not wait for it as well (it took
    /// 35 s instead of 5 s, and said a thread held the model when a request did).
    #[test]
    fn an_unload_does_not_wait_for_the_models_memory_while_a_request_holds_the_engine() {
        let options = LoadOptions::new("host.gguf");
        let loaded = host::load(&options, Instant::now()).expect("the host's model starts");
        let freed = Arc::new(Mutex::new(None));
        let tier = Tier { freed: freed.clone(), gone: DropLatch::new() };
        let loaded = loaded.waiting_for(vec![("the tiers of experts", tier.gone.watch())]);
        let request = loaded.engine();
        let begun = Instant::now();
        loaded.unload();
        let took = begun.elapsed();
        assert!(took < Duration::from_secs(10), "the unload took {took:?}");
        assert!(freed.lock().unwrap().is_none());
        drop(request);
        drop(tier);
    }

    /// A program that reads the JSON log takes the plan's context from fields, not from the
    /// sentence (#310).
    #[test]
    fn the_plans_line_of_the_context_has_its_figures_as_fields() {
        let options = LoadOptions::new("model.gguf");
        let lines = json_lines(|| log_context(&options, 262_144, "as asked", 1024, 131_072, 2));
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let fields = &line["fields"];
        assert_eq!(fields["event"], "load_context");
        assert_eq!(fields["context_tokens"], 262_144);
        assert_eq!(fields["pages"], 1024);
        assert_eq!(fields["request_max_tokens"], 131_072);
        assert_eq!(fields["parallel"], 2);
        // The text stays as it was.
        let message = fields["message"].as_str().unwrap();
        assert!(message.starts_with("plan: context of 262144 tokens"), "{message}");
        // `--max-request-context` below what a sequence holds is the most a request holds, as the
        // engine and `/v1/models` have it; one above it changes nothing.
        for (bound, most) in [(100_000, 100_000), (200_000, 131_072)] {
            let options =
                LoadOptions { max_request_context: Some(bound), ..LoadOptions::new("model.gguf") };
            let lines = json_lines(|| log_context(&options, 262_144, "as asked", 1024, 131_072, 2));
            let fields = &lines[0]["fields"];
            assert_eq!(fields["request_max_tokens"], most);
            let message = fields["message"].as_str().unwrap();
            let said = format!("a request holds at most {most} tokens");
            assert!(message.contains(&said), "{message}");
        }
    }

    /// `--help-json` lists these names and the loader dispatches through the same table, so an
    /// architecture the build runs cannot be left out of the list. Drafter files are not models
    /// the server loads as its main model.
    #[test]
    fn the_model_architectures_are_the_loaders_dispatch_table() {
        let names: Vec<&str> = architectures().collect();
        assert_eq!(names, ["qwen35", "qwen4exp", "muse-glimmer"]);
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "each architecture once");
        for name in &names {
            assert!(is_implemented(name), "{name}");
        }
        assert!(!is_implemented(host::ARCHITECTURE));
        assert!(!is_implemented(ares_model::dflash::ARCHITECTURE));
        assert!(!is_implemented(ares_model::qwen35::MTP_ARCHITECTURE));
        assert!(!is_implemented(ares_model::qwen4exp::weights::MTP_ARCHITECTURE));
    }
}
