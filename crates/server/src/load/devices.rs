//! The devices of a load: which the operator named or the driver reports,
//! what each is and has free, how they reach each other, and which one runs
//! the image tower. Facts the devices and Linux report; nothing is measured.

use ares_core::units::Bytes;
use ares_cuda::{AmdGpu, Device, DeviceInfo, MemInfo, Vendor, Wait};
use ares_model::qwen3vl;

use super::pool::Pool;
use super::{LoadError, join, refuse};
use crate::plan::{AttentionShares, Backend, DraftDevice, LoadOptions};

/// A device the server opened, of either backend, with its facts in the words of the CUDA
/// layer, which the plan reads ([`DeviceInfo`]): on Vulkan what the loader reports, the
/// multiprocessors as many as the attention kernels measured to run at once, and no compute
/// capability, memory interface or caches (unknown there).
#[derive(Clone, Debug)]
pub(crate) enum Opened {
    /// An NVIDIA device through CUDA or an AMD one through HIP ([`DeviceInfo::vendor`]).
    Cuda(Device),
    Vulkan(ares_vulkan::Device, Box<DeviceInfo>),
}

impl Opened {
    pub(crate) fn ordinal(&self) -> u32 {
        self.info().ordinal
    }

    pub(crate) fn info(&self) -> &DeviceInfo {
        match self {
            Opened::Cuda(device) => device.info(),
            Opened::Vulkan(_, info) => info,
        }
    }

    /// The backend the device runs, for the log.
    pub(crate) fn backend(&self) -> &'static str {
        match self {
            Opened::Cuda(device) => Backend::of_vendor(device.info().vendor()).name(),
            Opened::Vulkan(..) => Backend::Vulkan.name(),
        }
    }

    /// Its name across backends, as `--devices` takes it and llama.cpp names devices: `CUDA0`,
    /// `ROCm0`, `Vulkan1` ([`vulkan_name`]).
    pub(crate) fn name(&self) -> String {
        match self {
            Opened::Cuda(device) => native_name(device.info()),
            Opened::Vulkan(..) => vulkan_name(self.ordinal()),
        }
    }

    /// Whether the device takes host pages where they lie: a CUDA device always, a Vulkan
    /// device by its driver ([`ares_vulkan::Device::imports_host_pages`], #438).
    pub(crate) fn imports_host_pages(&self) -> bool {
        match self {
            Opened::Cuda(_) => true,
            Opened::Vulkan(device, _) => device.imports_host_pages(),
        }
    }

    /// Its memory free and in total now.
    pub(crate) fn mem_info(&self) -> Result<MemInfo, ares_gpu::Error> {
        Ok(match self {
            Opened::Cuda(device) => device.mem_info()?,
            Opened::Vulkan(device, _) => {
                let memory = device.mem_info()?;
                MemInfo { free: memory.free, total: memory.total }
            }
        })
    }

    /// The most bytes of one buffer it makes (`ares_gpu::Device::max_buffer_bytes`): no limit on
    /// CUDA, `maxBufferSize` on Vulkan (#257).
    pub(crate) fn largest_buffer(&self) -> u64 {
        match self {
            Opened::Cuda(device) => ares_gpu::Device::max_buffer_bytes(device),
            Opened::Vulkan(device, _) => ares_gpu::Device::max_buffer_bytes(device),
        }
    }

    /// What a plan may take of it now (`ares_gpu::Device::room`).
    pub(crate) fn room(&self) -> Result<u64, ares_gpu::Error> {
        match self {
            Opened::Cuda(device) => ares_gpu::Device::room(device),
            Opened::Vulkan(device, _) => ares_gpu::Device::room(device),
        }
    }

    /// Whether the device is an NVIDIA GPU: every device through CUDA, and a Vulkan device of
    /// that vendor (PCI vendor id 0x10de).
    pub(crate) fn nvidia(&self) -> bool {
        match self {
            Opened::Cuda(device) => device.info().vendor() == Vendor::Nvidia,
            Opened::Vulkan(device, _) => device.info().vendor_id == 0x10de,
        }
    }

    /// The device of the CUDA crate, for what runs on CUDA and HIP only; `None` on Vulkan.
    pub(crate) fn cuda(&self) -> Option<&Device> {
        match self {
            Opened::Cuda(device) => Some(device),
            Opened::Vulkan(..) => None,
        }
    }
}

/// The name of a device of CUDA or HIP across backends: `CUDA0`, `ROCm0`.
fn native_name(info: &DeviceInfo) -> String {
    Backend::of_vendor(info.vendor()).device_name(info.ordinal)
}

/// The devices of this machine as `ares --list-devices` prints them, one line each: the name
/// `--devices` and `--draft-device` take (`CUDA0`, `Vulkan1`, as llama.cpp names devices), the
/// backend, the GPU's name, its memory (and what is free where NVML or the amdgpu driver says),
/// whether it has memory of its own or shares the system's (unified), and the displays it
/// drives. A backend whose driver fails or reports nothing says so in its line.
pub fn list_devices() -> String {
    let mut out = String::new();
    let free_of = |pci: Option<(u32, u32, u32)>| -> String {
        let Some((domain, bus, device)) = pci else { return String::new() };
        let pci = ares_cuda::PciAddress { domain, bus, device };
        match ares_cuda::device_use(pci) {
            Ok(usage) => format!(", {} free", Bytes(usage.free)),
            Err(_) => String::new(),
        }
    };
    let displays_of = |pci: Option<(u32, u32, u32)>| -> String {
        let Some((domain, bus, device)) = pci else { return String::new() };
        let pci = ares_cuda::PciAddress { domain, bus, device };
        let displays = ares_cuda::vram::displays(pci);
        if displays.is_empty() {
            return String::new();
        }
        format!(
            ", drives a display ({})",
            join(displays.iter().map(|d| d.connector.as_str()), ", ")
        )
    };
    match ares_cuda::devices_of(Vendor::Nvidia) {
        Ok(known) if known.is_empty() => out.push_str("CUDA: the driver reports no device\n"),
        Ok(known) => {
            for info in &known {
                let pci = Some((info.pci.domain, info.pci.bus, info.pci.device));
                let runs = match info.check_class() {
                    Ok(()) => String::new(),
                    Err(error) => format!(" (not run by this build: {error})"),
                };
                out.push_str(&format!(
                    "{:<9} CUDA    {}, compute capability {}.{}: {}{}, own memory{}{runs}\n",
                    Backend::Cuda.device_name(info.ordinal),
                    info.name,
                    info.compute_capability.0,
                    info.compute_capability.1,
                    Bytes(info.total_memory),
                    free_of(pci),
                    displays_of(pci),
                ));
            }
        }
        Err(error) => out.push_str(&format!("CUDA: {error}\n")),
    }
    // A machine without an AMD card is not told of HIP, whose library is not looked for there.
    if !ares_cuda::amd_gpus().is_empty() {
        match hip_devices() {
            Ok(known) => {
                for info in &known {
                    let pci = Some((info.pci.domain, info.pci.bus, info.pci.device));
                    let memory = if info.is_integrated() {
                        "unified (the system's memory)"
                    } else {
                        "own memory"
                    };
                    let runs = match info.check_class() {
                        Ok(()) => String::new(),
                        Err(error) => format!(" (not run by this build: {error})"),
                    };
                    out.push_str(&format!(
                        "{:<9} HIP     {}, {}: {}{}, {memory}{}{runs}\n",
                        native_name(info),
                        info.name,
                        info.class_name(),
                        Bytes(info.total_memory),
                        free_of(pci),
                        displays_of(pci),
                    ));
                }
            }
            Err(error) => out.push_str(&format!("HIP: {error}\n")),
        }
    }
    match ares_vulkan::devices() {
        Ok(known) if known.is_empty() => out.push_str("Vulkan: the loader reports no device\n"),
        Ok(known) => {
            let places = llama_places(&known);
            for (info, place) in known.iter().zip(&places) {
                let pci = info.pci.map(|p| (p.domain, p.bus, p.device));
                // Whose memory NVML or the amdgpu driver counts.
                let counted = matches!(info.vendor_id, 0x10de | 0x1002);
                let memory = match info.device_type {
                    ares_vulkan::DeviceType::Integrated => "unified (the system's memory)",
                    _ => "own memory",
                };
                let (name, unnamed) = match place {
                    LlamaPlace::Named(at) => (Backend::Vulkan.device_name(*at), String::new()),
                    _ => (
                        "-".to_owned(),
                        format!(
                            " (no name: llama.cpp leaves it out, {}; --devices {} --backend \
                             vulkan takes it by the loader's number)",
                            place.why_left_out(&known),
                            info.ordinal
                        ),
                    ),
                };
                out.push_str(&format!(
                    "{name:<9} Vulkan  {} ({:?}): {}{}, {memory}{}{unnamed}\n",
                    info.name,
                    info.device_type,
                    Bytes(info.total_memory),
                    if counted { free_of(pci) } else { String::new() },
                    displays_of(pci),
                ));
            }
        }
        Err(error) => out.push_str(&format!("Vulkan: {error}\n")),
    }
    out
}

/// Where llama.cpp's Vulkan backend (ggml-vulkan's device list, without its
/// `GGML_VK_VISIBLE_DEVICES`) puts a device the loader reports, which gives its name `VulkanN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LlamaPlace {
    /// At this place: the device is `Vulkan<place>`.
    Named(u32),
    /// Left out: it is no discrete or integrated GPU (a virtual one, or another kind).
    NotAGpu,
    /// Left out: it cannot read 16-bit values from storage buffers (`storageBuffer16BitAccess`).
    No16BitStorage,
    /// Left out: the same GPU as the device at this index of the loader's list, through
    /// another driver that llama.cpp ranks lower.
    SameGpuAs(usize),
}

impl LlamaPlace {
    /// Why llama.cpp leaves the device out, for `--list-devices`.
    fn why_left_out(self, known: &[ares_vulkan::DeviceInfo]) -> String {
        match self {
            LlamaPlace::Named(_) => String::new(),
            LlamaPlace::NotAGpu => "no discrete or integrated GPU".to_owned(),
            LlamaPlace::No16BitStorage => "no 16-bit storage".to_owned(),
            LlamaPlace::SameGpuAs(at) => {
                let other = llama_places(known)[at];
                match other {
                    LlamaPlace::Named(n) => {
                        format!(
                            "the GPU of {} through another driver",
                            Backend::Vulkan.device_name(n)
                        )
                    }
                    _ => "a GPU listed through another driver".to_owned(),
                }
            }
        }
    }
}

/// `VkDriverId` values that llama.cpp ranks when two drivers expose one GPU.
pub(super) mod driver_id {
    pub(super) const AMD_PROPRIETARY: i32 = 1;
    pub(super) const AMD_OPEN_SOURCE: i32 = 2;
    pub(super) const MESA_RADV: i32 = 3;
    pub(in crate::load) const NVIDIA_PROPRIETARY: i32 = 4;
    pub(super) const INTEL_PROPRIETARY_WINDOWS: i32 = 5;
    pub(super) const INTEL_OPEN_SOURCE_MESA: i32 = 6;
    pub(super) const QUALCOMM_PROPRIETARY: i32 = 8;
    pub(super) const MOLTENVK: i32 = 14;
    pub(super) const MESA_TURNIP: i32 = 18;
    pub(super) const MESA_DOZEN: i32 = 23;
    pub(super) const MESA_NVK: i32 = 24;
}

/// The name of a driver by its `VkDriverId`, for the log; the number where this does not know it.
fn driver_name(id: i32) -> String {
    use driver_id::*;
    match id {
        AMD_PROPRIETARY => "AMD's proprietary driver".to_owned(),
        AMD_OPEN_SOURCE => "AMDVLK".to_owned(),
        MESA_RADV => "RADV".to_owned(),
        NVIDIA_PROPRIETARY => "NVIDIA's driver".to_owned(),
        INTEL_PROPRIETARY_WINDOWS => "Intel's driver".to_owned(),
        INTEL_OPEN_SOURCE_MESA => "Mesa ANV".to_owned(),
        QUALCOMM_PROPRIETARY => "Qualcomm's driver".to_owned(),
        MOLTENVK => "MoltenVK".to_owned(),
        MESA_TURNIP => "Turnip".to_owned(),
        MESA_DOZEN => "Dozen".to_owned(),
        MESA_NVK => "NVK".to_owned(),
        other => format!("driver {other}"),
    }
}

/// The log's line of how a Vulkan device takes memory that the host uses too (#438): the host's
/// own pages imported in place, or only memory the driver allocates, with the rule's reason, and
/// the driver's limit on allocations where it is one a long context could reach (the pieces of
/// the tier and of the far pool are an allocation each).
fn host_rule_line(rule: ares_vulkan::HostRule, driver: i32, max_allocations: u32) -> String {
    match rule {
        ares_vulkan::HostRule::Import => "host pages imported in place (the tier of experts and \
             K and V beyond VRAM are the process's own pages)"
            .to_owned(),
        ares_vulkan::HostRule::Allocate(_) => {
            let limit = if max_allocations < 65536 {
                format!(", at most {max_allocations} allocations")
            } else {
                String::new()
            };
            format!(
                "the driver's own memory, in pieces, for the tier of experts and K and V beyond \
                 VRAM ({}): {rule}{limit}",
                driver_name(driver)
            )
        }
    }
}

/// llama.cpp's rank of a driver among two that expose one GPU of the vendor `vendor_id`: the
/// lower is kept, and a driver it does not rank is ranked last.
fn driver_rank(vendor_id: u32, driver: i32) -> i32 {
    use driver_id::*;
    let ranked: &[i32] = match vendor_id {
        0x1002 => &[MESA_RADV, AMD_OPEN_SOURCE, AMD_PROPRIETARY],
        0x8086 => &[INTEL_OPEN_SOURCE_MESA, INTEL_PROPRIETARY_WINDOWS],
        0x10de => &[NVIDIA_PROPRIETARY, MESA_NVK],
        0x5143 => &[QUALCOMM_PROPRIETARY, MESA_TURNIP],
        _ => &[],
    };
    match ranked.iter().position(|d| *d == driver) {
        Some(at) => at as i32 + 1,
        None if driver == MESA_DOZEN => 100,
        None => i32::MAX,
    }
}

/// Where llama.cpp puts each device of `known` (the loader's list, without processor-based
/// devices), by index into `known`: its Vulkan backend takes, in the loader's order, the
/// discrete and integrated GPUs that read 16-bit values from storage buffers; of two that are
/// one GPU (the same `deviceUUID`, or the same LUID) through two drivers it keeps the driver it
/// ranks higher ([`driver_rank`]), and a device that replaces another goes to the end of the
/// list. With none taken it takes the first device. `ggml-vulkan.cpp`, `ggml_vk_instance_init`.
pub(crate) fn llama_places(known: &[ares_vulkan::DeviceInfo]) -> Vec<LlamaPlace> {
    use ares_vulkan::DeviceType::{Discrete, Integrated};
    let same_gpu = |a: &ares_vulkan::DeviceInfo, b: &ares_vulkan::DeviceInfo| {
        let same = a.uuid == b.uuid || (a.luid.is_some() && a.luid == b.luid);
        same && !(a.driver_id == driver_id::MOLTENVK && b.driver_id == driver_id::MOLTENVK)
    };
    let mut places = vec![LlamaPlace::NotAGpu; known.len()];
    let mut listed: Vec<usize> = Vec::new();
    for (i, info) in known.iter().enumerate() {
        if !matches!(info.device_type, Discrete | Integrated) {
            continue;
        }
        if !info.storage_16bit {
            places[i] = LlamaPlace::No16BitStorage;
            continue;
        }
        match listed.iter().position(|&k| same_gpu(&known[k], info)) {
            None => listed.push(i),
            Some(at) => {
                let old = listed[at];
                let rank =
                    |d: &ares_vulkan::DeviceInfo| driver_rank(known[old].vendor_id, d.driver_id);
                if rank(info) < rank(&known[old]) {
                    listed.remove(at);
                    listed.push(i);
                    places[old] = LlamaPlace::SameGpuAs(i);
                } else {
                    places[i] = LlamaPlace::SameGpuAs(old);
                }
            }
        }
    }
    if listed.is_empty() && !known.is_empty() {
        listed.push(0);
    }
    for (at, &i) in listed.iter().enumerate() {
        places[i] = LlamaPlace::Named(at as u32);
    }
    places
}

/// The name of the Vulkan device the loader numbers `ordinal`: `VulkanN` at llama.cpp's place
/// for it ([`llama_places`]), or `Vulkan device <ordinal>` (the loader's number, which
/// `--devices` takes with `--backend vulkan`) for one llama.cpp leaves out.
pub(crate) fn vulkan_name(ordinal: u32) -> String {
    let known = ares_vulkan::devices().unwrap_or_default();
    match known.iter().position(|info| info.ordinal == ordinal).map(|at| llama_places(&known)[at]) {
        Some(LlamaPlace::Named(n)) => Backend::Vulkan.device_name(n),
        _ => format!("Vulkan device {ordinal}"),
    }
}

/// The loader's numbers of the Vulkan devices `--devices` names: the numbers as given, or for
/// names (`Vulkan1`) the devices at those places of llama.cpp's list ([`llama_places`]).
/// `None` when it names none.
fn vulkan_named(
    options: &LoadOptions,
    known: &[ares_vulkan::DeviceInfo],
) -> Result<Option<Vec<u32>>, LoadError> {
    let Some(list) = &options.devices else { return Ok(None) };
    if options.device_backend != Some(Backend::Vulkan) {
        return Ok(Some(list.clone()));
    }
    let places = llama_places(known);
    let at = |n: u32| places.iter().position(|p| *p == LlamaPlace::Named(n));
    list.iter()
        .map(|&n| {
            at(n).map(|i| known[i].ordinal).ok_or_else(|| {
                let names = (0..).map_while(|n| at(n).map(|_| Backend::Vulkan.device_name(n)));
                refuse(format!(
                    "--devices: there is no {}; the Vulkan devices as llama.cpp names them are {} \
                     (ares --list-devices)",
                    Backend::Vulkan.device_name(n),
                    join(names, ", ")
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// The loader's numbers of the Vulkan devices a load takes before [`preferred`]: those
/// `--devices` names ([`vulkan_named`]), checked; without it every device but the second driver
/// of a GPU another driver exposes too, as llama.cpp leaves it out ([`LlamaPlace::SameGpuAs`]):
/// two logical devices on one card would split a model over the same memory.
fn vulkan_ordinals(
    options: &LoadOptions,
    known: &[ares_vulkan::DeviceInfo],
) -> Result<Vec<u32>, LoadError> {
    let all: Vec<u32> = known.iter().map(|info| info.ordinal).collect();
    let named_list = vulkan_named(options, known)?;
    if named_list.is_some() {
        return named(named_list.as_deref(), &all);
    }
    let places = llama_places(known);
    let mut ordinals = Vec::new();
    for (info, place) in known.iter().zip(&places) {
        match place {
            LlamaPlace::SameGpuAs(at) => tracing::info!(
                "skipped: Vulkan device {} ({}): the GPU of Vulkan device {} through another \
                 driver; --devices {} --backend vulkan names it to use it instead",
                info.ordinal,
                info.name,
                known[*at].ordinal,
                info.ordinal
            ),
            _ => ordinals.push(info.ordinal),
        }
    }
    named(Some(&ordinals), &all)
}

/// The devices of `held` as one backend's, for the runtime: all CUDA or all Vulkan (a load
/// opens the devices of one backend).
pub(crate) enum Devices {
    Cuda(Vec<Device>),
    Vulkan(Vec<ares_vulkan::Device>),
}

impl Devices {
    pub(crate) fn of(held: &[Held]) -> Self {
        match held.first().map(|h| &h.device) {
            Some(Opened::Vulkan(..)) => Devices::Vulkan(
                held.iter()
                    .filter_map(|h| match &h.device {
                        Opened::Vulkan(device, _) => Some(device.clone()),
                        Opened::Cuda(_) => None,
                    })
                    .collect(),
            ),
            _ => Devices::Cuda(held.iter().filter_map(|h| h.device.cuda().cloned()).collect()),
        }
    }
}

/// A device that was opened, what it had free then, and what a plan may take
/// of it ([`Device::room`]: the free memory less a reserve, or under a cap).
pub(crate) struct Held {
    pub(crate) device: Opened,
    pub(crate) free: u64,
    pub(crate) room: u64,
    /// What the engine leaves on the device, for the log.
    pub(crate) limit: String,
    /// What the process held there by NVML's count, when NVML says: an
    /// unload checks against it what came back, since the expert slots give
    /// and take VRAM while the model runs.
    pub(crate) own: Option<u64>,
    /// On Vulkan, what the process held in the device's heap by the driver's count
    /// (`ares_vulkan::Device::own_usage`) when it was opened, where the driver says.
    pub(crate) usage: Option<u64>,
    /// What was held of the device's heap when it was opened, by other programs and by this
    /// process, where the driver says ([`Elsewhere`]).
    pub(crate) others: Option<Elsewhere>,
    /// The bytes it copies inside its memory a second, measured at load ([`copy_rate`]) where
    /// the load holds several devices.
    pub(crate) rate: Option<f64>,
    /// The memory it shares with the host, where its memory is the system's.
    pub(crate) pool: Option<Pool>,
}

impl Held {
    /// The device's name across backends ([`Opened::name`]).
    pub(crate) fn name(&self) -> String {
        self.device.name()
    }
}

/// What was held of a device's heap when it was opened, by the driver's count (#133).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Elsewhere {
    /// What other programs held, and this process's CUDA contexts ([`held_by_others`]).
    pub(crate) others: u64,
    /// What this process already held of the heap. `VK_EXT_memory_budget` counts a process's
    /// usage, not one logical device's, so this is what its other Vulkan devices on the card
    /// still held: a load before this one, the self-check's correctness loads and the device of
    /// its kernel check.
    pub(crate) process: u64,
}

impl Held {
    /// What the process took on the device since it was opened: on Vulkan by the driver's
    /// count of the process's own usage, which other programs do not move, else by what the
    /// device has free now ([`taken`]).
    pub(crate) fn taken(&self) -> Result<(u64, u64), ares_gpu::Error> {
        let free = self.device.mem_info()?.free;
        let usage = match &self.device {
            Opened::Vulkan(device, _) => device.own_usage(),
            Opened::Cuda(_) => None,
        };
        Ok((taken(self.free, free, self.usage, usage), free))
    }
}

/// What a process took on a device between two readings: the growth of its own usage where the
/// driver counts it at both (`usage_*`), else what the device has free less (`free_*`).
///
/// The free memory is no measure on RADV: its budget of a heap is the heap less the larger of
/// the process's own count and the kernel's count of the whole card, and the process's count
/// takes in a buffer the kernel placed in system memory, the kernel's does not. Once the
/// process's count is the larger, what other programs hold drops out of the difference (an
/// RX 9070 XT whose weights had gone to system memory said 9.81 GiB taken for 11.02 GiB; #133).
pub(crate) fn taken(
    free_then: u64,
    free_now: u64,
    usage_then: Option<u64>,
    usage_now: Option<u64>,
) -> u64 {
    match (usage_then, usage_now) {
        (Some(then), Some(now)) => now.saturating_sub(then),
        _ => free_then.saturating_sub(free_now),
    }
}

/// What is held elsewhere of a device that has `total`, where the driver's budget leaves `free`
/// and counts `own` for this process (all its Vulkan devices on the card, not one logical
/// device): the rest, which is other programs' and this process's CUDA contexts (about 370 MiB
/// on an RTX 3060 after the self-check's CUDA rows, with what the process held besides).
/// What the process holds itself is `own` ([`Elsewhere::process`]). A plan takes only what the budget leaves free,
/// since a buffer the kernel finds no room for in video memory goes to system memory for good
/// (`docs/dev/architecture/vulkan.md`), so this is what a refusal names beside what a plan may
/// take.
pub(crate) fn held_by_others(total: u64, free: u64, own: u64) -> u64 {
    total.saturating_sub(free).saturating_sub(own)
}

/// The backend a load runs on ([`default_backend`] unless the operator named one), said in the
/// log with the reason.
pub(crate) fn backend(options: &LoadOptions) -> Result<Backend, LoadError> {
    let (backend, why) = backend_of(options)?;
    // Only a choice of the default asks the driver (which `default_backend` loaded already); a
    // named backend never loads it here.
    let named = options.backend.is_some() || options.device_backend.is_some();
    // Without a Vulkan device the load is refused, and the refusal names the driver.
    let too_old = || {
        let version = ares_cuda::driver_version(Vendor::Nvidia);
        matches!(version, Err(ares_cuda::Error::DriverTooOld { .. }))
            && ares_vulkan::devices().is_ok_and(|known| !known.is_empty())
    };
    if warns_of_the_driver(backend, named, ares_cuda::BUILT_CLASSES, too_old) {
        tracing::warn!("backend: {}, {why}", backend.name());
    } else {
        tracing::info!("backend: {}, {why}", backend.name());
    }
    Ok(backend)
}

/// Has the process drive the devices of `backend`: one process drives NVIDIA's cards through CUDA
/// or AMD's through HIP, not both ([`ares_cuda::choose_vendor`]), beside any through Vulkan.
fn drive(backend: Backend) -> Result<(), LoadError> {
    let Some(vendor) = backend.vendor() else { return Ok(()) };
    if ares_cuda::choose_vendor(vendor) {
        return Ok(());
    }
    let other = ares_cuda::chosen_vendor().map_or("the other", |v| Backend::of_vendor(v).name());
    Err(refuse(format!(
        "this server already runs devices through {other}, and one process runs either CUDA's or \
         HIP's: name --backend vulkan for this model, or serve it from a server of its own"
    )))
}

/// The devices HIP reports, for the list of the machine's: a build without kernels for AMD's cards
/// has the reason instead, and does not load HIP. A load asks [`super::no_gpu::native_devices`].
fn hip_devices() -> Result<Vec<DeviceInfo>, LoadError> {
    if ares_cuda::BUILT_GFX.is_empty() {
        return Err(refuse(NO_HIP_KERNELS));
    }
    Ok(ares_cuda::devices_of(Vendor::Amd)?)
}

/// Whether the choice of `backend` is a warning: a CUDA driver too old for this build runs the
/// GPUs through Vulkan, which is slower, where a newer driver could run a GPU of a class the
/// build has code for (`classes`) through CUDA. A build without kernels runs none, so its choice
/// of Vulkan is no warning, and neither is a backend the operator `named`.
fn warns_of_the_driver(
    backend: Backend,
    named: bool,
    classes: &[(u32, u32)],
    too_old: impl FnOnce() -> bool,
) -> bool {
    backend == Backend::Vulkan && !named && !classes.is_empty() && too_old()
}

/// Why the default choice is Vulkan in a build without CUDA kernels.
pub(super) const NO_KERNELS: &str =
    "this build has no CUDA kernels (built without the CUDA toolkit)";

/// Why a build runs no AMD card through HIP.
pub(super) const NO_HIP_KERNELS: &str = "this build has no kernels for AMD's cards (built without ROCm's compiler); they run through \
     Vulkan (--backend vulkan)";

/// Why a CUDA driver older than the build needs ([`ares_cuda::Error::DriverTooOld`]) sends the
/// load to Vulkan, for a build with code for `classes`. The old driver is not asked for its
/// devices, so this names the classes a newer driver runs through CUDA without promising that
/// this machine's GPUs are among them; a build without kernels runs none.
pub(super) fn old_driver(error: &ares_cuda::Error, classes: &[(u32, u32)]) -> String {
    let Some((last, first)) = classes.split_last() else {
        return NO_KERNELS.to_owned();
    };
    let class = |(major, minor): &(u32, u32)| format!("{major}.{minor}");
    let named = match first {
        [] => class(last),
        _ => format!("{} or {}", join(first.iter().map(class), ", "), class(last)),
    };
    format!("{error}; a newer driver runs a GPU of compute capability {named} through CUDA")
}

/// [`backend`], and why.
pub(crate) fn backend_of(options: &LoadOptions) -> Result<(Backend, String), LoadError> {
    match (options.backend, options.device_backend) {
        (Some(asked), Some(named)) if asked != named => {
            return Err(refuse(format!(
                "--devices names {} devices and --backend {}: a model's devices run on one \
                 backend",
                named.device_prefix(),
                asked.option()
            )));
        }
        (Some(backend), _) => return Ok((backend, "as --backend names".to_owned())),
        (None, Some(backend)) => {
            return Ok((
                backend,
                format!("as --devices names ({} devices)", backend.device_prefix()),
            ));
        }
        (None, None) => {}
    }
    let (backend, why) = automatic_backend().map_err(refuse)?;
    Ok(beside_the_drafter(backend, format!("since {why}"), options.draft_device))
}

/// The choice `backend` with its reason, but Vulkan in place of HIP where `--draft-device` names a
/// Vulkan device: the drafter and the model run on one backend, and both cards run through Vulkan.
fn beside_the_drafter(
    backend: Backend,
    why: String,
    drafter: Option<DraftDevice>,
) -> (Backend, String) {
    match (backend, drafter) {
        (Backend::Hip, Some(DraftDevice::Own(_, Some(Backend::Vulkan)))) => {
            (Backend::Vulkan, "as --draft-device names (a Vulkan device)".to_owned())
        }
        _ => (backend, why),
    }
}

/// The backend of a load the operator named none for, and why: CUDA or Vulkan by the CUDA driver
/// ([`default_backend`]), and in place of Vulkan HIP where every card of the machine is an AMD
/// card of a generation it was tested on ([`with_amd_cards`]). HIP is loaded only for such cards.
fn automatic_backend() -> Result<(Backend, String), String> {
    let library_named = std::env::var_os(ares_cuda::LIBRARY_ENV).is_some();
    let (backend, why) = default_backend(ares_cuda::devices_of(Vendor::Nvidia), library_named)?;
    if backend != Backend::Vulkan || ares_cuda::BUILT_GFX.is_empty() {
        return Ok((backend, why));
    }
    let hip = || ares_cuda::devices_of(Vendor::Amd);
    let kernels = (ares_cuda::BUILT_GFX, ares_cuda::TESTED_GFX);
    let vulkan = || ares_vulkan::devices().unwrap_or_default();
    Ok(with_amd_cards(why, &ares_cuda::amd_gpus(), kernels, hip, vulkan))
}

/// The backend of a machine whose choice by the CUDA driver is Vulkan, for the reason `why`, with
/// the AMD GPUs `cards` that Linux knows, in a build with kernels for the targets `built`, of
/// which `tested` have run on a card ([`ares_cuda::TESTED_GFX`]). HIP where one of the cards (not
/// an integrated GPU) is of a tested target and `hip` reports it, and no other card would be lost
/// or run untested kernels by it: every other AMD card is of a tested target too, and `vulkan`
/// lists no card of another vendor that Vulkan would use beside it. Else Vulkan, and the reason
/// says what HIP could run when it is named.
fn with_amd_cards(
    why: String,
    cards: &[AmdGpu],
    (built, tested): (&[&str], &[&str]),
    hip: impl FnOnce() -> ares_cuda::Result<Vec<DeviceInfo>>,
    vulkan: impl FnOnce() -> Vec<ares_vulkan::DeviceInfo>,
) -> (Backend, String) {
    let of_built: Vec<AmdGpu> = cards.iter().filter(|c| c.gfx.runs(built)).copied().collect();
    let Some(runs) = card_names(&of_built, tested) else {
        let untried = card_names(&of_built, built).map_or(String::new(), |cards| {
            format!(
                "; --backend hip tries the kernels this build has for {cards}, which are for \
                 testers so far"
            )
        });
        return (Backend::Vulkan, why + &untried);
    };
    let through_hip = |g: ares_cuda::Gfx| g.runs(built) && g.runs(tested);
    let of_a_card = |info: &DeviceInfo| !info.is_integrated() && info.gfx.is_some_and(through_hip);
    let others = cards.iter().map(|c| c.gfx).filter(|g| !g.is_integrated() && !through_hip(*g));
    let mut others: Vec<String> = others.map(|g| g.class_name()).collect();
    // An AMD card without the compute driver is not in Linux's list, only in Vulkan's.
    let listed = |at: ares_vulkan::PciAddress| {
        let at = (at.domain, at.bus, at.device);
        cards.iter().any(|c| (c.pci.domain, c.pci.bus, c.pci.device) == at)
    };
    let foreign = |d: &ares_vulkan::DeviceInfo| {
        d.device_type == ares_vulkan::DeviceType::Discrete
            && (d.vendor_id != 0x1002 || d.pci.is_some_and(|at| !listed(at)))
            && d.storage_16bit
    };
    others.extend(vulkan().into_iter().filter(foreign).map(|d| d.name));
    if !others.is_empty() {
        let why = format!(
            "{why}; HIP would run {runs}, but not {} beside it, so all run through Vulkan \
             (--backend hip takes HIP)",
            join(others, ", ")
        );
        return (Backend::Vulkan, why);
    }
    match hip() {
        Ok(known) if known.iter().any(of_a_card) => {
            (Backend::Hip, format!("{why}, and there is an AMD card this build runs: {runs}"))
        }
        Ok(_) => (Backend::Vulkan, format!("{why}; HIP does not report {runs}")),
        Err(error) => {
            (Backend::Vulkan, format!("{why}; {runs} would run through HIP, but {error}"))
        }
    }
}

/// The generations of the AMD GPUs `cards` that are of one of `targets`, each once; `None` where
/// there is none. An integrated GPU does not count: it runs through HIP only by name.
pub(super) fn card_names(cards: &[AmdGpu], targets: &[&str]) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    for card in cards.iter().filter(|c| !c.gfx.is_integrated() && c.gfx.runs(targets)) {
        let name = card.gfx.class_name();
        if !names.contains(&name) {
            names.push(name);
        }
    }
    (!names.is_empty()).then(|| join(names, ", "))
}

/// The backend of a load the operator named none for, from what the CUDA driver reported, and
/// why. CUDA where the driver reports a device of a class this build runs. Vulkan, which runs
/// every other GPU, where there is no CUDA driver (no library, and [`ares_cuda::LIBRARY_ENV`]
/// names none), a driver older than this build needs ([`ares_cuda::DRIVER_NEEDED`], also one
/// it names), no CUDA device, or none of a class this build runs (a build without the CUDA
/// toolkit runs none). Any other failure of the driver refuses the load with its error: a CUDA
/// driver that is there and fails (cuInit, a library that does not match the kernel module, a
/// named library that does not load) is not turned into the slower backend in silence.
pub(crate) fn default_backend(
    cuda: ares_cuda::Result<Vec<DeviceInfo>>,
    library_named: bool,
) -> Result<(Backend, String), String> {
    match cuda {
        Ok(known) if known.is_empty() => {
            Ok((Backend::Vulkan, "the CUDA driver reports no device".to_owned()))
        }
        Ok(known) => {
            if known.iter().any(|info| info.check_class().is_ok()) {
                return Ok((
                    Backend::Cuda,
                    "the CUDA driver reports a device of a class this build runs".to_owned(),
                ));
            }
            let why = if ares_cuda::BUILT_CLASSES.is_empty() {
                NO_KERNELS.to_owned()
            } else {
                format!(
                    "the CUDA driver reports no device of a class this build runs: {}",
                    join(
                        known.iter().map(|info| format!(
                            "device {} ({}, compute capability {}.{})",
                            info.ordinal,
                            info.name,
                            info.compute_capability.0,
                            info.compute_capability.1
                        )),
                        ", "
                    )
                )
            };
            Ok((Backend::Vulkan, why))
        }
        Err(error @ ares_cuda::Error::LibraryNotFound(..)) if !library_named => {
            Ok((Backend::Vulkan, format!("there is no CUDA driver ({error})")))
        }
        Err(error @ ares_cuda::Error::DriverTooOld { .. }) => {
            Ok((Backend::Vulkan, old_driver(&error, ares_cuda::BUILT_CLASSES)))
        }
        Err(error) if error.code() == Some(super::no_gpu::CUDA_NO_DEVICE) => {
            Ok((Backend::Vulkan, format!("the CUDA driver reports no device ({error})")))
        }
        Err(error) => Err(format!(
            "the CUDA driver failed: {error}{}. The load does not fall back to Vulkan by itself: \
             mend the driver, or name --backend vulkan to run the GPUs through Vulkan",
            if library_named {
                format!(" (the library {} names)", ares_cuda::LIBRARY_ENV)
            } else {
                String::new()
            }
        )),
    }
}

/// Opens the devices the operator named, or all the driver reports, on the backend of the load
/// ([`backend`]), and says in the log what each is and which backend runs it. A device the
/// backend cannot run is skipped ([`runnable`], [`hold_vulkan_devices`]).
pub(crate) fn hold_devices(options: &LoadOptions) -> Result<(Vec<u32>, Vec<Held>), LoadError> {
    hold_devices_on(options, backend(options)?)
}

/// [`hold_devices`] on `backend`, which the caller took from [`backend`].
pub(crate) fn hold_devices_on(
    options: &LoadOptions,
    backend: Backend,
) -> Result<(Vec<u32>, Vec<Held>), LoadError> {
    let (mut ordinals, mut held) = match backend {
        Backend::Cuda | Backend::Hip => hold_native_devices(options, backend)?,
        Backend::Vulkan => hold_vulkan_devices(options)?,
    };
    order_by_role(fixed_order(options), &mut ordinals, &mut held);
    Ok((ordinals, held))
}

/// Why the held devices keep the order they are held in, or `None` where the copy rate measured
/// at load orders them ([`order_by_role`]). `--devices` gives the order. Without it, `--shares`
/// and given shares of the attention heads keep the driver's order: each share is the device's
/// at its place in that order (as llama.cpp's `-ts` takes them, and as the estimate before a
/// load counts them), so a measured order would move a share to another device.
pub(crate) fn fixed_order(options: &LoadOptions) -> Option<&'static str> {
    if options.devices.is_some() {
        Some("as --devices names them")
    } else if options.shares.is_some() {
        Some("the driver's order, which --shares follows")
    } else if matches!(options.attention, AttentionShares::Given(_)) {
        Some("the driver's order, which the given shares of the attention heads follow")
    } else {
        None
    }
}

/// Bytes a device copies inside its memory a second (read and written), measured at load: the
/// fastest of three copies of 64 MiB after one to warm up. A step of a model reads its weights
/// and its K and V at about this rate, so it is what makes one card faster than another for
/// the dense parts.
fn copy_rate<B: ares_gpu::Gpu>(device: &B::Device) -> Result<f64, ares_gpu::Error> {
    use ares_gpu::{DeviceBuffer as _, Event as _, Stream as _};
    const BYTES: u64 = 64 << 20;
    let src = B::DeviceBuffer::new(device, BYTES)?;
    let dst = B::DeviceBuffer::new(device, BYTES)?;
    let stream = B::Stream::new(device)?;
    let (start, end) = (B::Event::timed(device)?, B::Event::timed(device)?);
    let best = ares_core::timing::fastest(1, 1, 3, |_| {
        start.record(&stream)?;
        // SAFETY: two buffers of `BYTES` bytes of this device; what they hold does not matter.
        unsafe { stream.copy(dst.ptr(), src.ptr(), BYTES as usize)? };
        end.record(&stream)?;
        end.synchronize()?;
        end.elapsed_ms_since(&start)
    })?;
    let ms = f64::from(best[0]);
    Ok(if ms > 0.0 { 2.0 * BYTES as f64 / (ms / 1e3) } else { 0.0 })
}

/// [`copy_rate`] of a held device; `None` where the measurement fails (the log says why).
fn measured_rate(device: &Opened) -> Option<f64> {
    let rate = match device {
        Opened::Cuda(device) => copy_rate::<ares_gpu::Cuda>(device),
        Opened::Vulkan(device, _) => copy_rate::<ares_gpu::Vulkan>(device),
    };
    match rate {
        Ok(rate) if rate > 0.0 => Some(rate),
        Ok(_) => None,
        Err(error) => {
            tracing::warn!("{}: its copy rate was not measured: {error}", device.name());
            None
        }
    }
}

/// The order of the held devices, which gives their roles: the first is the main device (a
/// model on one device of several goes there; with `--split tensor` and `--devices` a mixture's
/// mixer), and a split by layers follows the order. Where `fixed` says why, the devices keep the
/// order they are held in ([`fixed_order`]); otherwise they are ordered by their copy rate
/// measured at load ([`copy_rate`]), the fastest first, where one is faster by more than
/// [`RATE_TIE`] (a tie keeps the driver's order). The log names each device's place and why.
fn order_by_role(fixed: Option<&str>, ordinals: &mut [u32], held: &mut [Held]) {
    if held.len() < 2 {
        return;
    }
    let rates: Vec<Option<f64>> = held.iter().map(|h| measured_rate(&h.device)).collect();
    let order = if fixed.is_some() { (0..held.len()).collect() } else { by_rate(&rates) };
    let why = if let Some(fixed) = fixed {
        fixed.to_owned()
    } else if order.iter().enumerate().all(|(i, at)| i == *at) {
        "the fastest by the copy rate measured at load first; the driver's order is that order"
            .to_owned()
    } else {
        "the fastest by the copy rate measured at load first".to_owned()
    };
    apply_order(&order, ordinals);
    apply_order(&order, held);
    let rates: Vec<Option<f64>> = order.iter().map(|&i| rates[i]).collect();
    for (h, rate) in held.iter_mut().zip(&rates) {
        h.rate = *rate;
        if let (Some(rate), Opened::Cuda(device)) = (rate, &h.device) {
            remember_native_rate(device.info().ordinal, *rate);
        }
    }
    tracing::info!(
        "device order: {} ({why}); {} is the main device (a model on one device goes there, a \
         split by layers follows the order)",
        join(
            held.iter().zip(&rates).map(|(h, rate)| match rate {
                Some(rate) => format!("{} ({:.0} GB/s)", h.name(), rate / 1e9),
                None => format!("{} (not measured)", h.name()),
            }),
            ", "
        ),
        held[0].name()
    );
}

/// The copy rates of the CUDA or HIP devices measured in this process, by ordinal (a process has
/// the devices of one of the two): a load measures them ([`order_by_role`]), and the estimate
/// before a load ([`native_rates`]) takes them from here.
static NATIVE_RATES: std::sync::Mutex<Vec<(u32, f64)>> = std::sync::Mutex::new(Vec::new());

fn remember_native_rate(ordinal: u32, rate: f64) {
    let mut rates = NATIVE_RATES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    rates.retain(|(o, _)| *o != ordinal);
    rates.push((ordinal, rate));
}

/// The copy rates of `used` for the estimate before a load (`crate::recommend`), as a load of
/// several devices measures them ([`copy_rate`]): from an earlier load of this process, or
/// measured now on a device opened for it; `None` for fewer than two devices or where one is
/// not measured (the estimate then goes by the bandwidth the devices report, [`bandwidth`]).
pub(crate) fn native_rates(used: &[DeviceInfo]) -> Option<Vec<f64>> {
    if used.len() < 2 || !ares_cuda::choose_vendor(used[0].vendor()) {
        return None;
    }
    used.iter()
        .map(|info| {
            let known = NATIVE_RATES
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .find(|(o, _)| *o == info.ordinal)
                .map(|(_, rate)| *rate);
            known.or_else(|| {
                let device = Device::open(info.ordinal, Wait::Block).ok()?;
                let rate = copy_rate::<ares_gpu::Cuda>(&device).ok().filter(|r| *r > 0.0)?;
                remember_native_rate(info.ordinal, rate);
                Some(rate)
            })
        })
        .collect()
}

/// Two devices whose copy rates differ by less than this share of the faster one's are a tie.
const RATE_TIE: f64 = 0.05;

/// The order of devices by `rates` (the fastest first, a device not measured last), a tie
/// ([`RATE_TIE`]) keeping the order given: indices into `rates`.
fn by_rate(rates: &[Option<f64>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rates.len()).collect();
    // Insertion: a device goes ahead of one before it only when it is faster by more than a tie.
    for i in 1..order.len() {
        let mut j = i;
        while j > 0 {
            let (a, b) = (rates[order[j - 1]], rates[order[j]]);
            let ahead = match (a, b) {
                (None, Some(_)) => true,
                (Some(a), Some(b)) => b > a * (1.0 + RATE_TIE),
                _ => false,
            };
            if !ahead {
                break;
            }
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    order
}

/// Puts `items` in `order`: item `i` becomes the one at `order[i]` before.
fn apply_order<T>(order: &[usize], items: &mut [T]) {
    for i in 0..order.len() {
        // The item that belongs at `i` was swapped away from `order[i]` if that is before `i`:
        // follow it to where it is now.
        let mut from = order[i];
        while from < i {
            from = order[from];
        }
        items.swap(i, from);
    }
}

/// The ordinals of `list` (what `--devices` names) among `known` (all of them when it names
/// none), checked.
fn named(list: Option<&[u32]>, known: &[u32]) -> Result<Vec<u32>, LoadError> {
    let ordinals: Vec<u32> = match list {
        Some(list) => {
            for (i, ordinal) in list.iter().enumerate() {
                if !known.contains(ordinal) {
                    return Err(refuse(format!(
                        "--devices: there is no device {ordinal}; the driver reports {}",
                        join(known.iter(), ", ")
                    )));
                }
                if list[..i].contains(ordinal) {
                    return Err(refuse(format!("--devices names device {ordinal} twice")));
                }
            }
            list.to_vec()
        }
        None => known.to_vec(),
    };
    if ordinals.is_empty() {
        return Err(refuse("--devices names no device"));
    }
    Ok(ordinals)
}

/// The devices of `ordinals` (all in `known`) a load without `--devices` takes on Vulkan: the
/// discrete GPUs when there is one, since an integrated GPU next to it (the one in most desktop
/// processors) shares the system's memory and is slower; every device when there is none, or
/// when the operator named them.
fn preferred(known: &[ares_vulkan::DeviceInfo], ordinals: &[u32], named: bool) -> Vec<u32> {
    let discrete = |ordinal: &u32| {
        known.iter().any(|info| {
            info.ordinal == *ordinal && info.device_type == ares_vulkan::DeviceType::Discrete
        })
    };
    if named || !ordinals.iter().any(discrete) {
        return ordinals.to_vec();
    }
    ordinals.iter().copied().filter(discrete).collect()
}

/// The devices of `backend` (CUDA or HIP) a load with `options` would use: those it names, or
/// all, of the classes this build runs. The same rule as the load's own, without opening
/// a device and without a word in the log.
pub(crate) fn usable_native(
    options: &LoadOptions,
    backend: Backend,
) -> Result<Vec<DeviceInfo>, LoadError> {
    let known = super::no_gpu::native_devices(backend)?;
    let ordinals = named(
        options.devices.as_deref(),
        &known.iter().map(|info| info.ordinal).collect::<Vec<_>>(),
    )?;
    let mut used = Vec::new();
    let mut refused = Vec::new();
    // In the order they are named, as a load takes them.
    for ordinal in &ordinals {
        let info = known.iter().find(|info| info.ordinal == *ordinal).expect("a known device");
        match info.check_class() {
            Ok(()) => used.push(info.clone()),
            Err(error) => refused.push(error.to_string()),
        }
    }
    if used.is_empty() {
        return Err(refuse(refused.join("\n")));
    }
    if options.devices.is_none() && !used.iter().all(DeviceInfo::is_integrated) {
        used.retain(|info| !info.is_integrated());
    }
    Ok(used)
}

/// The devices a load with `options` would use, in words: the backend, and of each its number, name
/// and memory. No device is opened.
pub(crate) fn hardware(options: &LoadOptions) -> Result<String, LoadError> {
    let (backend, used) = hardware_devices(options)?;
    Ok(hardware_said(backend, &used))
}

/// How many devices a load with `options` would use. No device is opened. `hardware` uses the same
/// list.
pub(crate) fn count(options: &LoadOptions) -> Result<usize, LoadError> {
    Ok(hardware_devices(options)?.1.len())
}

/// One device of a load as `hardware` names it: its number, name and memory.
type DeviceSaid = (u32, String, u64);

/// The backend and the devices a load with `options` would use.
fn hardware_devices(options: &LoadOptions) -> Result<(Backend, Vec<DeviceSaid>), LoadError> {
    let (backend, _) = backend_of(options)?;
    let used: Vec<DeviceSaid> = match backend {
        Backend::Cuda | Backend::Hip => {
            let used = usable_native(options, backend)?.into_iter();
            used.map(|info| (info.ordinal, info.name, info.total_memory)).collect()
        }
        Backend::Vulkan => {
            let used = usable_vulkan(options)?.into_iter();
            used.map(|info| (info.ordinal, info.name, info.total_memory)).collect()
        }
    };
    Ok((backend, used))
}

fn hardware_said(backend: Backend, used: &[DeviceSaid]) -> String {
    let each = used.iter().map(|(ordinal, name, memory)| {
        format!("{} {name} {memory}", backend.device_name(*ordinal))
    });
    format!("[{}]", join(each, ", "))
}

/// The Vulkan devices a load with `options` would use, as [`usable_native`].
pub(crate) fn usable_vulkan(
    options: &LoadOptions,
) -> Result<Vec<ares_vulkan::DeviceInfo>, LoadError> {
    let known = super::no_gpu::vulkan_devices(options)?;
    usable_vulkan_of(options, &known)
}

/// [`usable_vulkan`] of the devices `known`.
pub(super) fn usable_vulkan_of(
    options: &LoadOptions,
    known: &[ares_vulkan::DeviceInfo],
) -> Result<Vec<ares_vulkan::DeviceInfo>, LoadError> {
    let ordinals = vulkan_ordinals(options, known)?;
    let used = preferred(known, &ordinals, options.devices.is_some());
    // In the order they are named, as a load takes them.
    let info = |ordinal: &u32| known.iter().find(|info| info.ordinal == *ordinal).cloned();
    Ok(used.iter().filter_map(info).collect())
}

/// What of `tried` (a device each, or why it cannot run the model) the load keeps: those that
/// can, the others skipped with a log line while one remains; when none remains, the load is
/// refused with the reason of each.
fn survivors<T>(tried: Vec<Result<T, String>>) -> Result<Vec<T>, LoadError> {
    let mut runs = Vec::new();
    let mut refused = Vec::new();
    for outcome in tried {
        match outcome {
            Ok(device) => runs.push(device),
            Err(reason) => refused.push(reason),
        }
    }
    if runs.is_empty() {
        return Err(refuse(refused.join("\n")));
    }
    for reason in &refused {
        tracing::warn!("skipped: {reason}");
    }
    Ok(runs)
}

/// [`hold_devices`] on Vulkan: the devices the loader reports, by its index. Without
/// `--devices`, the discrete GPUs when there is one ([`preferred`]). A device that cannot open
/// (below Vulkan 1.2) or cannot load the attention kernels (what the weight kernels need: the
/// integer dot product, 8- and 16-bit storage, subgroups of 32 or 64) is skipped with the reason
/// while another remains, as a CUDA device of an untested class is ([`runnable`]).
fn hold_vulkan_devices(options: &LoadOptions) -> Result<(Vec<u32>, Vec<Held>), LoadError> {
    let known = super::no_gpu::vulkan_devices(options)?;
    tracing::info!("Vulkan: {} device(s); the devices run through the Vulkan backend", known.len());
    super::placement::watch_allocations();
    let ordinals = vulkan_ordinals(options, &known)?;
    let preferred = preferred(&known, &ordinals, options.devices.is_some());
    for info in known
        .iter()
        .filter(|info| ordinals.contains(&info.ordinal) && !preferred.contains(&info.ordinal))
    {
        tracing::info!(
            "skipped: Vulkan device {} ({}, {:?}): a discrete GPU is there; --devices names it \
             to use it",
            info.ordinal,
            info.name,
            info.device_type
        );
    }
    let ordinals = preferred;
    let open = |ordinal: u32| -> ares_vulkan::Result<(ares_vulkan::Device, u32)> {
        let device = ares_vulkan::Device::open(ordinal)?;
        // A device the attention kernels do not run on is left out here, by name.
        ares_vulkan::AttentionKernels::load(&device)?;
        let multiprocessors = device.multiprocessors()?.count;
        // The streams of the steps take the timestamps of the step profile (`--step-profile`).
        // A device whose queue writes no timestamps serves all the same: its profile lines
        // have the host's side only.
        if let Err(error) = device.profile_streams(options.step_profile.is_some()) {
            tracing::warn!(
                "Vulkan device {ordinal}: the step profile has no device times for it: {error}"
            );
        }
        Ok((device, multiprocessors))
    };
    let opened = survivors(
        ordinals
            .iter()
            .map(|&ordinal| {
                open(ordinal).map_err(|error| format!("Vulkan device {ordinal}: {error}"))
            })
            .collect(),
    )
    .map_err(|refused| match options.devices {
        // Others than those named may run.
        Some(_) => refused,
        None => super::no_gpu::no_vulkan(options, &refused.to_string().replace('\n', "; ")),
    })?;
    let ordinals = opened.iter().map(|(device, _)| device.info().ordinal).collect();
    let reports = ares_vulkan::device_reports().unwrap_or_default();
    let mut held = Vec::new();
    for (device, multiprocessors) in opened {
        if let Some(report) = reports.get(device.info().ordinal as usize) {
            tracing::info!("device {}: {}", device.info().ordinal, kernel_widths(report));
        }
        tracing::info!(
            "device {}: host memory: {}",
            device.info().ordinal,
            host_rule_line(device.host_rule(), device.info().driver_id, device.max_allocations())
        );
        let info = device.info();
        let facts = DeviceInfo {
            ordinal: info.ordinal,
            name: info.name.clone(),
            uuid: info.uuid,
            compute_capability: (0, 0),
            gfx: None,
            total_memory: info.total_memory,
            pci: info.pci.map_or(ares_cuda::PciAddress { domain: 0, bus: 0, device: 0 }, |p| {
                ares_cuda::PciAddress { domain: p.domain, bus: p.bus, device: p.device }
            }),
            multiprocessors,
            memory_bus_width_bits: 0,
            memory_clock_khz: 0,
            max_shared_per_block_optin: 0,
            l2_cache_bytes: 0,
        };
        let pool = Pool::of(&device, options.ram, super::vram::cap_of(info.ordinal));
        let limit = super::vram::limit_vulkan(&device, pool.as_ref());
        let device = Opened::Vulkan(device, Box::new(facts));
        let memory = device.mem_info()?;
        let room = device.room()?;
        let usage = match &device {
            Opened::Vulkan(device, _) => device.own_usage(),
            Opened::Cuda(_) => None,
        };
        let others = usage.map(|own| Elsewhere {
            others: held_by_others(memory.total, memory.free, own),
            process: own,
        });
        held.push(Held {
            device,
            free: memory.free,
            room,
            limit,
            own: None,
            usage,
            others,
            rate: None,
            pool,
        });
        describe(&held[held.len() - 1]);
    }
    Ok((ordinals, held))
}

/// What a Vulkan device's driver is and how its kernels run: the width of their subgroups
/// (required by every pipeline, or picked by the driver), the range a pipeline may require,
/// whether the tile kernels require 32 apart from the rest, and its cooperative matrices.
fn kernel_widths(report: &ares_vulkan::DeviceReport) -> String {
    let width = match report.required_subgroup {
        Some(n) => format!("subgroups of {n} required by every pipeline"),
        None => format!("subgroups of {} (the driver's own)", report.subgroup_size),
    };
    let range = match report.subgroup_range {
        Some((least, most)) if least < most => {
            format!(", a pipeline may require {least} to {most}")
        }
        _ => String::new(),
    };
    let tiles = if report.tiles_at_32 { ", the tile kernels 32" } else { "" };
    let matrices = match &report.matrix_gate {
        ares_vulkan::MatrixGate::Absent => "no cooperative matrices".to_owned(),
        ares_vulkan::MatrixGate::Off(why) => format!("cooperative matrices off: {why}"),
        ares_vulkan::MatrixGate::Trusted(why) | ares_vulkan::MatrixGate::Checked(why) => {
            format!("cooperative matrices {} ({why})", report.cooperative_matrix.join(", "))
        }
    };
    let faults = if report.device_faults {
        "device faults reported (VK_EXT_device_fault)"
    } else {
        "no device fault reports"
    };
    format!(
        "{} {}; {width}{range}{tiles}; {matrices}; {faults}",
        report.driver_name, report.driver_info
    )
}

/// [`hold_devices`] on CUDA or HIP. Without `--devices` an integrated GPU of AMD's is left out
/// where there is a card, as on Vulkan ([`preferred`]).
fn hold_native_devices(
    options: &LoadOptions,
    backend: Backend,
) -> Result<(Vec<u32>, Vec<Held>), LoadError> {
    let known = super::no_gpu::native_devices(backend)?;
    drive(backend)?;
    let vendor = ares_cuda::vendor();
    if let Ok((major, minor)) = ares_cuda::driver_version(vendor) {
        tracing::info!(
            "{} driver {major}.{minor}, {} device(s){}",
            backend.name(),
            known.len(),
            match std::env::var_os(vendor.library_env()) {
                Some(path) =>
                    format!(", library {} ({})", path.to_string_lossy(), vendor.library_env()),
                None => String::new(),
            }
        );
    }
    let ordinals = named(
        options.devices.as_deref(),
        &known.iter().map(|info| info.ordinal).collect::<Vec<_>>(),
    )?;
    let mut ordinals = runnable(&known, &ordinals)?;
    let integrated =
        |ordinal: &u32| known.iter().any(|info| info.ordinal == *ordinal && info.is_integrated());
    if options.devices.is_none() && !ordinals.iter().all(integrated) {
        for ordinal in ordinals.iter().filter(|ordinal| integrated(ordinal)) {
            tracing::info!(
                "skipped: {}, an integrated GPU: a card is there; --devices names it to use it",
                backend.device_name(*ordinal)
            );
        }
        ordinals.retain(|ordinal| !integrated(ordinal));
    }
    let mut held = Vec::new();
    for ordinal in &ordinals {
        let device = Device::open(*ordinal, Wait::Block)?;
        // HIP sets some 150 MiB of the card aside with a process's first stream (scratch memory
        // for the kernels, `GpuAgent::ReserveScratch` of ROCr, and a queue) and keeps them. The
        // copies are timed before the count, so that a plan does not take them for free.
        let opened = Opened::Cuda(device.clone());
        let rate = (backend == Backend::Hip).then(|| measured_rate(&opened)).flatten();
        // Before the limit: on an AMD card this waits until the kernel has wiped what the process
        // gave back (the last model, the copies' buffers), which the reserve would take for the
        // memory of other programs.
        let free = device.mem_info()?.free;
        let limit = super::vram::limit(&device)?;
        let room = device.room()?;
        let own = ares_cuda::device_use(device.info().pci).ok().map(|u| u.own);
        held.push(Held {
            device: opened,
            free,
            room,
            limit,
            own,
            usage: None,
            others: None,
            rate: None,
            pool: None,
        });
        describe(&held[held.len() - 1]);
        if backend == Backend::Hip {
            describe_amd(&held[held.len() - 1], rate);
        }
    }
    Ok((ordinals, held))
}

/// What the log says of an AMD card besides [`describe`]: whether the processor reaches all of its
/// memory, and the `rate` of its copies. The rate is the first thing a load measures: it needs
/// memory, a stream and the card's clock, so that a log with a sensible rate says that these
/// work.
fn describe_amd(held: &Held, rate: Option<f64>) {
    let name = held.name();
    let info = held.device.info();
    if let Some((visible, all)) =
        ares_cuda::visible_memory(info.pci).filter(|_| !info.is_integrated())
    {
        if visible >= all {
            tracing::info!("{name}: the processor reaches all of its memory (resizable BAR)");
        } else {
            tracing::warn!(
                "{name}: the processor reaches {} of its {}: Resizable BAR is off in the \
                 machine's firmware, and with it the host's writes into the card's memory are \
                 slower",
                Bytes(visible),
                Bytes(all)
            );
        }
    }
    match rate {
        Some(rate) => tracing::info!(
            "{name}: copies inside its memory at {:.0} GB/s, by its own clock",
            rate / 1e9
        ),
        None => tracing::warn!(
            "{name}: its copies took no time by its own clock: what is measured at load (the \
             choice of kernels, the shares of a split) goes by a clock that does not run"
        ),
    }
}

/// The devices of `ordinals` (all in `known`) this build runs
/// ([`DeviceInfo::check_class`]): CUDA runs only on the GPU classes it was tested
/// on. A device of another class is skipped with a log line while others remain;
/// when none remains, the load is refused with the reason of each.
fn runnable(known: &[DeviceInfo], ordinals: &[u32]) -> Result<Vec<u32>, LoadError> {
    survivors(
        ordinals
            .iter()
            .map(|ordinal| {
                let info =
                    known.iter().find(|info| info.ordinal == *ordinal).expect("a known device");
                info.check_class().map(|()| *ordinal).map_err(|error| error.to_string())
            })
            .collect(),
    )
}

/// The device the image tower runs on: in the RAM home, where every new image
/// uploads its weights, the one with the fastest link to the host, as Linux
/// reports it, and then the most multiprocessors; in the VRAM home the most
/// multiprocessors, then the link. Facts the devices report, no measurement:
/// which device computes a block faster is not measured at load.
pub(crate) fn tower_device(infos: &[&DeviceInfo], home: qwen3vl::Home) -> usize {
    let link = |info: &DeviceInfo| link_rate(info).unwrap_or(0.0);
    let key = |info: &DeviceInfo| match home {
        qwen3vl::Home::Ram => (link(info), f64::from(info.multiprocessors)),
        qwen3vl::Home::Vram => (f64::from(info.multiprocessors), link(info)),
    };
    (0..infos.len())
        .max_by(|&a, &b| {
            key(infos[a])
                .partial_cmp(&key(infos[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.cmp(&a))
        })
        .unwrap_or(0)
}

/// [`tower_device`] among `held`, for a tower whose weights stay in `home`.
pub(crate) fn tower_of(held: &[Held], home: qwen3vl::Home) -> usize {
    tower_device(&held.iter().map(|h| h.device.info()).collect::<Vec<_>>(), home)
}

/// The rate of a device's link to its slot, as Linux reports it
/// ([`ares_cuda::link_directory`]): transfers per second times lanes (only its ratio between
/// devices is used).
fn link_rate(info: &DeviceInfo) -> Option<f64> {
    let base = ares_cuda::link_directory(info.pci);
    let read = |name: &str| std::fs::read_to_string(base.join(name)).ok();
    let speed: f64 = read("current_link_speed")?.split_whitespace().next()?.parse().ok()?;
    let width: f64 = read("current_link_width")?.trim().parse().ok()?;
    Some(speed * width)
}

/// What the load log says of the kernels a CUDA device runs besides its class: the Turing paths
/// on a Turing card (not tuned there) and in a test build of them on any card; and that an AMD card
/// is of a generation nobody has tested ([`ares_cuda::TESTED_GFX`]).
fn kernel_paths(info: &DeviceInfo) -> &'static str {
    if let Some(gfx) = info.gfx {
        return match gfx.runs(ares_cuda::TESTED_GFX) {
            true => "",
            false => ", kernels for testers so far (#514)",
        };
    }
    match (info.turing_paths(), ares_cuda::TURING_PATHS) {
        (false, _) => "",
        (true, false) => ", the kernels' Turing paths (not tuned for a Turing card yet)",
        (true, true) => ", the kernels' Turing paths (a test build of them)",
    }
}

/// The link of a device to its slot, as Linux reports it.
fn pci_link(info: &DeviceInfo) -> Option<String> {
    let base = ares_cuda::link_directory(info.pci);
    let read =
        |name: &str| std::fs::read_to_string(base.join(name)).ok().map(|s| s.trim().to_owned());
    Some(format!("{} x{}", read("current_link_speed")?, read("current_link_width")?))
}

/// The bound on a device's memory bandwidth that it reports, in bits per
/// second: only its ratio between devices is used.
pub(crate) fn bandwidth(info: &DeviceInfo) -> f64 {
    f64::from(info.memory_bus_width_bits) * f64::from(info.memory_clock_khz) * 1e3
}

/// The multiprocessors of a Vulkan device, `count` of them, and where the number is from: the
/// attention of a step is cut for it.
fn multiprocessors_line(device: &Opened, count: u32) -> String {
    let measured = match device {
        Opened::Vulkan(device, _) => device.multiprocessors().is_ok_and(|found| found.measured),
        Opened::Cuda(_) => false,
    };
    let from = if measured { "measured" } else { "by its driver" };
    format!("{count} multiprocessors or compute units ({from})")
}

pub(crate) fn describe(held: &Held) {
    let info = held.device.info();
    crate::progress::fact(
        &format!("Device {}", info.ordinal),
        format_args!(
            "{} on {}, {} of {} free",
            info.name,
            held.device.backend(),
            Bytes(held.free),
            Bytes(info.total_memory)
        ),
    );
    if held.device.cuda().is_none() {
        tracing::info!(
            "device {}: {} on {}, {} of {} free{}, {}, PCI {}{}; {}: a plan may take {}",
            info.ordinal,
            info.name,
            held.device.backend(),
            Bytes(held.free),
            Bytes(info.total_memory),
            held.others
                .map(|e| format!(
                    " (held elsewhere: {}; by this process already: {})",
                    Bytes(e.others),
                    Bytes(e.process)
                ))
                .unwrap_or_default(),
            multiprocessors_line(&held.device, info.multiprocessors),
            info.pci,
            pci_link(info).map(|link| format!(" ({link})")).unwrap_or_default(),
            held.limit,
            Bytes(held.room),
        );
        if let Opened::Vulkan(device, _) = &held.device {
            super::placement::describe_memory(device);
            tracing::info!("device {}: {}", info.ordinal, device.handoff_note());
        }
        return;
    }
    tracing::info!(
        "device {}: {} on {}, {}{}, {} of {} free, memory interface {} bit at {} MHz, PCI {}{}; \
         {}: a plan may take {}",
        info.ordinal,
        info.name,
        held.device.backend(),
        info.class_name(),
        kernel_paths(info),
        Bytes(held.free),
        Bytes(info.total_memory),
        info.memory_bus_width_bits,
        info.memory_clock_khz / 1000,
        info.pci,
        pci_link(info).map(|link| format!(" ({link})")).unwrap_or_default(),
        held.limit,
        Bytes(held.room),
    );
}

/// Says how the devices of a split by layers on Vulkan hand rows to each other: the route the
/// mesh of each pair takes, which is found by a real exchange over it (`ares_vulkan::Mesh`), as
/// the engine's own finds it.
fn describe_vulkan_links(devices: &[ares_vulkan::Device]) -> Result<(), LoadError> {
    for pair in devices.windows(2) {
        let mesh = ares_vulkan::Mesh::new(pair, 1).map_err(ares_gpu::Error::from)?;
        let how = match mesh.route() {
            ares_vulkan::Route::Peer => "straight into the other's memory",
            ares_vulkan::Route::Host => "through host memory both devices reach",
            ares_vulkan::Route::Staged => {
                "through a buffer of each device, between which the host copies"
            }
        };
        tracing::info!("link {} -> {}: rows go {how}", pair[0].ordinal(), pair[1].ordinal());
        for (route, why) in mesh.rejected() {
            tracing::debug!("link {}: not {route:?}: {why}", pair[0].ordinal());
        }
    }
    Ok(())
}

/// Says how the devices of a split reach each other. On CUDA this is the rule of
/// `ares_cuda::Mesh::new`: the exchanges among all devices go directly when every pair has
/// peer access, and what goes from one device to one other (a split by layers) takes its
/// pair's route.
pub(crate) fn describe_links(held: &[Held]) -> Result<(), LoadError> {
    if held.len() < 2 {
        return Ok(());
    }
    if let Devices::Vulkan(devices) = Devices::of(held) {
        return describe_vulkan_links(&devices);
    }
    let amd = held[0].device.info().vendor() == Vendor::Amd;
    let mut all = true;
    let mut some = false;
    for a in held {
        for b in held {
            let (from, to) = (a.device.ordinal(), b.device.ordinal());
            if from != to {
                let (access, rank) = ares_cuda::peer_access(from, to)?;
                all &= access;
                some |= access;
                tracing::info!(
                    "link {from} -> {to}: {}",
                    if access {
                        format!("peer access (the driver's rank of the link: {rank})")
                    } else if ares_cuda::driver_peer_access(from, to).is_ok_and(|(says, _)| says) {
                        "HIP reports peer access, which the engine does not use yet (#514)"
                            .to_owned()
                    } else {
                        "no peer access".to_owned()
                    }
                );
            }
        }
    }
    if all {
        tracing::info!("the devices exchange directly, from device to device");
    } else if some {
        tracing::warn!(
            "only some pairs of the devices have peer access: a split by layers hands rows over \
             directly between those, and every exchange among all devices (a tensor split) goes \
             through page-locked host memory, which is slower"
        );
    } else if amd {
        tracing::info!("the devices exchange through page-locked host memory");
    } else {
        tracing::warn!(
            "the devices exchange through page-locked host memory, which is slower for a tensor \
             split: {} names a driver library with peer access, if the system has one",
            ares_cuda::LIBRARY_ENV
        );
    }
    Ok(())
}

/// The ordinals of `held`, for the log.
pub(crate) fn ordinals(held: &[Held]) -> String {
    join(held.iter().map(|h| h.device.ordinal()), ", ")
}

/// What a plan goes by of one device: an open one ([`facts`]), or one that is only known by what
/// the driver and NVML report of it (`crate::recommend`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DeviceFacts {
    pub(crate) ordinal: u32,
    /// What a plan may take of it.
    pub(crate) room: u64,
    pub(crate) multiprocessors: u32,
    /// What its share of a split goes by: its copy rate measured at load where every device of
    /// the plan has one ([`copy_rate`], `rate_measured`), else the bound on its memory bandwidth
    /// it reports ([`bandwidth`]).
    pub(crate) bandwidth: f64,
    /// Whether `bandwidth` is the measured copy rate.
    pub(crate) rate_measured: bool,
    /// All the memory it has.
    pub(crate) total: u64,
    /// What other programs and this process held of it, where the driver says ([`Held::others`]).
    pub(crate) others: Option<Elsewhere>,
    /// The most bytes of one buffer it makes ([`Opened::largest_buffer`]); `u64::MAX` where
    /// that is not known (a device the plan did not open).
    pub(crate) largest_buffer: u64,
}

/// Logs, for each Vulkan device of `held`, the pipelines of kernels made for it so far and the
/// time the driver took: at a first start the driver compiles every one, which took minutes on
/// a loaded machine (#345), and it keeps them in its cache on disk for the next start.
pub(crate) fn log_pipelines(held: &[Held]) {
    for h in held {
        if let Opened::Vulkan(device, info) = &h.device {
            let (made, took) = device.pipelines_made();
            if made > 0 {
                let slowest: Vec<String> = device
                    .slowest_pipelines()
                    .iter()
                    .map(|(name, took)| format!("{name} {:.1} s", took.as_secs_f64()))
                    .collect();
                tracing::info!(
                    "device {}: {made} pipelines of the kernels made in {:.1} s by the driver \
                     (it compiles them at a first start and takes them from its cache on disk \
                     at later ones); the slowest: {}",
                    info.ordinal,
                    took.as_secs_f64(),
                    slowest.join(", ")
                );
            }
        }
    }
}

/// The facts of each of `held`, in their order.
pub(crate) fn facts(held: &[Held]) -> Vec<DeviceFacts> {
    let (rates, measured) = split_rates(
        &held.iter().map(|h| h.rate).collect::<Vec<_>>(),
        &held.iter().map(|h| bandwidth(h.device.info())).collect::<Vec<_>>(),
    );
    let of = |(h, rate): (&Held, &f64)| {
        let info = h.device.info();
        DeviceFacts {
            ordinal: info.ordinal,
            room: h.room,
            multiprocessors: info.multiprocessors,
            bandwidth: *rate,
            rate_measured: measured,
            total: info.total_memory,
            others: h.others,
            largest_buffer: h.device.largest_buffer(),
        }
    };
    held.iter().zip(&rates).map(of).collect()
}

/// What the shares of a split go by, of devices with the copy rates `measured` at load and the
/// bounds `reported` ([`bandwidth`]): the measured rates where every device of several has one,
/// else the reported ones (the two are not of one scale); and whether they are the measured.
fn split_rates(measured: &[Option<f64>], reported: &[f64]) -> (Vec<f64>, bool) {
    match measured.iter().copied().collect::<Option<Vec<f64>>>() {
        Some(rates) if rates.len() > 1 => (rates, true),
        _ => (reported.to_vec(), false),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn the_hardware_of_a_load_is_its_backend_names_and_memory() {
        let cards = [(0, "RTX 4070".to_owned(), 12), (1, "RTX 3060".to_owned(), 11)];
        let said = hardware_said(Backend::Cuda, &cards);
        assert_eq!(said, "[CUDA0 RTX 4070 12, CUDA1 RTX 3060 11]");
        assert_ne!(said, hardware_said(Backend::Vulkan, &cards));
    }

    /// Item 4 of chunk G2: a split's shares go by the copy rates measured at load where every
    /// device of several has one, else by the bandwidth the devices report.
    #[test]
    fn a_splits_shares_go_by_the_measured_copy_rate_where_every_device_has_one() {
        let reported = [3.0e12, 2.0e12];
        assert_eq!(split_rates(&[Some(430e9), Some(330e9)], &reported), (vec![430e9, 330e9], true));
        assert_eq!(split_rates(&[Some(430e9), None], &reported), (reported.to_vec(), false));
        assert_eq!(split_rates(&[Some(430e9)], &[3.0e12]), (vec![3.0e12], false));
    }

    /// RADV's budget of the video memory heap of a discrete card (Mesa's
    /// `radv_get_memory_budget_properties`): the heap less the larger of the process's own count
    /// and the kernel's count of the whole card, plus the process's own count. What the
    /// engine reads as free is that less the process's own count.
    fn radv_free(heap: u64, own: u64, card: u64) -> u64 {
        heap - own.max(card).min(heap)
    }

    /// #133, on the RX 9070 XT's numbers before #154: other programs held 1.21 GiB, and the
    /// model's 11.02 GiB went partly to system memory (the kernel's count of the card holds only
    /// what lives there). The free memory said 9.81 GiB taken; the process's own count says
    /// what was taken.
    #[test]
    fn what_a_load_took_on_vulkan_is_the_growth_of_its_own_usage() {
        const MIB: u64 = 1 << 20;
        let heap = 16_128 * MIB;
        let others = 1_239 * MIB;
        let model = 11_284 * MIB;
        let in_vram = 8_000 * MIB;
        let free_then = radv_free(heap, 0, others);
        let free_now = radv_free(heap, model, others + in_vram);
        assert_eq!(taken(free_then, free_now, None, None), model - others);
        assert_eq!(taken(free_then, free_now, Some(0), Some(model)), model);
        // Without the driver's count of the process, the free memory is all there is.
        assert_eq!(taken(free_then, free_now, Some(0), None), model - others);
        // What other programs hold, from the same readings at the open.
        assert_eq!(held_by_others(heap, free_then, 0), others);
        // Once everything lives in video memory the two measures agree.
        let free_now = radv_free(heap, model, others + model);
        assert_eq!(taken(free_then, free_now, None, None), model);
    }

    pub(in crate::load) fn cuda_card(ordinal: u32, compute_capability: (u32, u32)) -> DeviceInfo {
        DeviceInfo {
            ordinal,
            name: format!("Card {ordinal}"),
            uuid: [0; 16],
            compute_capability,
            gfx: None,
            total_memory: 12 << 30,
            pci: ares_cuda::PciAddress { domain: 0, bus: ordinal + 1, device: 0 },
            multiprocessors: 28,
            memory_bus_width_bits: 192,
            memory_clock_khz: 7_501_000,
            max_shared_per_block_optin: 101_376,
            l2_cache_bytes: 3 << 20,
        }
    }

    /// Without `--backend`: CUDA where its driver reports a device this build runs; Vulkan
    /// where there is no CUDA driver, no device or none this build runs, with the reason; a
    /// CUDA driver that is there and fails refuses the load with its error.
    #[test]
    fn the_default_backend_says_why_and_does_not_hide_a_failing_cuda_driver() {
        let driver_error = |code: i32, name: &str| ares_cuda::Error::Driver {
            call: "cuInit",
            code,
            name: name.to_owned(),
            description: "a description".to_owned(),
        };
        // No library and none named: a machine without the NVIDIA driver.
        let missing = || {
            ares_cuda::Error::LibraryNotFound(Vendor::Nvidia, "libcuda.so.1: not found".to_owned())
        };
        let (backend, why) = default_backend(Err(missing()), false).unwrap();
        assert_eq!(backend, Backend::Vulkan);
        assert!(why.starts_with("there is no CUDA driver"), "{why}");
        // A library ARES_LIBCUDA names that does not load is the operator's to mend.
        let refused = default_backend(Err(missing()), true).unwrap_err();
        assert!(refused.starts_with("the CUDA driver failed: "), "{refused}");
        assert!(refused.contains(ares_cuda::LIBRARY_ENV), "{refused}");
        assert!(refused.contains("--backend vulkan"), "{refused}");
        // cuInit: no device is Vulkan's; a library that does not match the module is refused.
        let (backend, why) =
            default_backend(Err(driver_error(100, "CUDA_ERROR_NO_DEVICE")), false).unwrap();
        assert_eq!(backend, Backend::Vulkan);
        assert!(why.contains("CUDA_ERROR_NO_DEVICE"), "{why}");
        let mismatch = driver_error(803, "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH");
        let refused = default_backend(Err(mismatch), false).unwrap_err();
        assert!(refused.contains("CUDA_ERROR_SYSTEM_DRIVER_MISMATCH"), "{refused}");
        assert!(refused.contains("does not fall back to Vulkan"), "{refused}");
        let old = ares_cuda::Error::MissingSymbol(Vendor::Nvidia, "cuMemMap");
        let refused = default_backend(Err(old), false).unwrap_err();
        assert!(refused.contains("cuMemMap"), "{refused}");
        // A driver older than the build needs runs the GPUs through Vulkan and says so, also
        // where ARES_LIBCUDA names it.
        let too_old = || ares_cuda::Error::DriverTooOld {
            vendor: Vendor::Nvidia,
            found: (12, 8),
            needed: (13, 0),
        };
        for named in [false, true] {
            let (backend, why) = default_backend(Err(too_old()), named).unwrap();
            assert_eq!(backend, Backend::Vulkan);
            assert_eq!(why, old_driver(&too_old(), ares_cuda::BUILT_CLASSES));
        }
        // The devices the driver reports.
        let (backend, why) = default_backend(Ok(Vec::new()), false).unwrap();
        assert_eq!((backend, why.as_str()), (Backend::Vulkan, "the CUDA driver reports no device"));
        let (backend, why) = default_backend(Ok(vec![cuda_card(0, (7, 0))]), false).unwrap();
        assert_eq!(backend, Backend::Vulkan);
        if ares_cuda::BUILT_CLASSES.is_empty() {
            assert!(why.contains("without the CUDA toolkit"), "{why}");
        } else {
            assert!(why.contains("device 0 (Card 0, compute capability 7.0)"), "{why}");
            let runs = ares_cuda::BUILT_CLASSES[0];
            let both = vec![cuda_card(0, (7, 0)), cuda_card(1, runs)];
            assert_eq!(default_backend(Ok(both), true).unwrap().0, Backend::Cuda);
        }
    }

    /// A driver too old for the build is not asked for its devices, so what the load says names
    /// the classes a newer driver runs through CUDA and promises nothing for this machine's
    /// GPUs; a build without kernels says that, and it is no warning, since no driver brings
    /// CUDA to it.
    #[test]
    fn a_driver_too_old_names_what_a_newer_one_runs() {
        let old = ares_cuda::Error::DriverTooOld {
            vendor: Vendor::Nvidia,
            found: (12, 8),
            needed: (13, 0),
        };
        let why = old_driver(&old, &[(7, 5), (8, 0), (12, 0)]);
        let driver = "the CUDA driver implements CUDA 12.8, and this build needs 13.0 or newer";
        assert!(why.starts_with(driver), "{why}");
        let classes =
            "a newer driver runs a GPU of compute capability 7.5, 8.0 or 12.0 through CUDA";
        assert!(why.ends_with(classes), "{why}");
        assert!(!why.contains("run the GPUs through CUDA"), "{why}");
        assert!(old_driver(&old, &[(8, 6)]).ends_with("capability 8.6 through CUDA"));
        assert_eq!(old_driver(&old, &[]), NO_KERNELS);

        let yes = || true;
        assert!(warns_of_the_driver(Backend::Vulkan, false, &[(8, 6)], yes));
        assert!(!warns_of_the_driver(Backend::Vulkan, false, &[], yes), "no kernels");
        assert!(!warns_of_the_driver(Backend::Vulkan, true, &[(8, 6)], yes), "named");
        assert!(!warns_of_the_driver(Backend::Vulkan, false, &[(8, 6)], || false), "new driver");
        assert!(!warns_of_the_driver(Backend::Cuda, false, &[(8, 6)], yes));
    }

    /// An AMD card takes the place of Vulkan only where one of its generation has shown that HIP
    /// runs right on it; until then the log says how to try it, and HIP is not asked.
    #[test]
    fn an_amd_card_runs_through_hip_by_itself_once_its_generation_is_tested() {
        let gpu = |gfx| AmdGpu {
            pci: ares_cuda::PciAddress { domain: 0, bus: 3, device: 0 },
            gfx: ares_cuda::Gfx(gfx),
            gpu_id: 1,
        };
        let reported =
            |gfx: u32| DeviceInfo { gfx: Some(ares_cuda::Gfx(gfx)), ..cuda_card(0, (0, 0)) };
        let why = || "there is no CUDA driver".to_owned();
        let not_asked = || -> ares_cuda::Result<Vec<DeviceInfo>> { panic!("HIP was asked") };
        let built = ["gfx11-generic", "gfx12-generic"];
        // No AMD GPU, one this build has no code for, or only an integrated one: as before.
        for cards in [vec![], vec![gpu(0x1030)], vec![gpu(0x1103)]] {
            let choice = with_amd_cards(why(), &cards, (&built, &built), not_asked, Vec::new);
            assert_eq!(choice, (Backend::Vulkan, why()));
        }
        // A card of a generation nobody has tested.
        let cards = [gpu(0x1036), gpu(0x1201)];
        let (backend, said) = with_amd_cards(why(), &cards, (&built, &[]), not_asked, Vec::new);
        assert_eq!(backend, Backend::Vulkan);
        assert!(said.contains("--backend hip") && said.contains("RX 9070"), "{said}");
        // A tested one, as HIP reports it, fails to, or does not know it.
        let tested = (&built[..], &built[1..]);
        let take = |hip| with_amd_cards(why(), &cards, tested, move || hip, Vec::new);
        assert_eq!(take(Ok(vec![reported(0x1036), reported(0x1201)])).0, Backend::Hip);
        assert_eq!(take(Ok(vec![reported(0x1036)])).0, Backend::Vulkan);
        let missing = ares_cuda::Error::LibraryNotFound(Vendor::Amd, "libamdhip64".to_owned());
        let (backend, said) = take(Err(missing));
        assert_eq!(backend, Backend::Vulkan);
        assert!(said.contains("HIP driver library could not be loaded"), "{said}");
    }

    /// A card that HIP would leave out, or run with kernels nobody has tried, keeps the machine on
    /// Vulkan, which runs them all; an integrated GPU does not.
    #[test]
    fn a_card_hip_cannot_take_keeps_the_machine_on_vulkan() {
        let gpu = |gfx| AmdGpu {
            pci: ares_cuda::PciAddress { domain: 0, bus: 3, device: 0 },
            gfx: ares_cuda::Gfx(gfx),
            gpu_id: 1,
        };
        let reported =
            |gfx: u32| DeviceInfo { gfx: Some(ares_cuda::Gfx(gfx)), ..cuda_card(0, (0, 0)) };
        let kernels = (&["gfx10-3-generic", "gfx12-generic"][..], &["gfx12-generic"][..]);
        let take = |cards: &[u32], beside: Vec<ares_vulkan::DeviceInfo>| {
            let known = cards.iter().map(|g| reported(*g)).collect();
            let cards: Vec<AmdGpu> = cards.iter().map(|g| gpu(*g)).collect();
            with_amd_cards("no CUDA".to_owned(), &cards, kernels, || Ok(known), || beside)
        };
        use ares_vulkan::DeviceType::{Discrete, Integrated};
        let of = |vendor_id, device_type| ares_vulkan::DeviceInfo {
            vendor_id,
            ..vulkan_card(0, device_type)
        };
        // Alone, with its twin, beside an integrated GPU, as Vulkan lists it too.
        assert_eq!(take(&[0x1201], vec![of(0x1002, Discrete)]).0, Backend::Hip);
        assert_eq!(take(&[0x1201, 0x1200, 0x1036], vec![of(0x8086, Integrated)]).0, Backend::Hip);
        // An old AMD card that only Vulkan lists, at an address of its own.
        let at = |bus| Some(ares_vulkan::PciAddress { domain: 0, bus, device: 0, function: 0 });
        let old = |bus| ares_vulkan::DeviceInfo { pci: at(bus), ..of(0x1002, Discrete) };
        assert_eq!(take(&[0x1201], vec![old(3)]).0, Backend::Hip);
        assert_eq!(take(&[0x1201], vec![old(3), old(4)]).0, Backend::Vulkan);
        // Beside an RX 6800 (kernels nobody has tried), an RX 5700 (none), an NVIDIA card.
        for (cards, beside, named) in [
            (vec![0x1201, 0x1030], vec![], "RDNA 2"),
            (vec![0x1201, 0x1010], vec![], "gfx1010"),
            (vec![0x1201], vec![of(0x10de, Discrete)], "GPU 0"),
        ] {
            let (backend, said) = take(&cards, beside);
            assert_eq!(backend, Backend::Vulkan, "{said}");
            assert!(said.contains(named) && said.contains("--backend hip"), "{said}");
        }
    }

    #[test]
    fn a_drafter_on_a_vulkan_device_takes_the_model_there() {
        let choice = |backend, drafter| beside_the_drafter(backend, String::new(), drafter).0;
        let on = |backend| Some(DraftDevice::Own(1, backend));
        assert_eq!(choice(Backend::Hip, on(Some(Backend::Vulkan))), Backend::Vulkan);
        for drafter in [None, Some(DraftDevice::Head), on(None), on(Some(Backend::Hip))] {
            assert_eq!(choice(Backend::Hip, drafter), Backend::Hip);
        }
        // CUDA stays: the load refuses the drafter by name.
        assert_eq!(choice(Backend::Cuda, on(Some(Backend::Vulkan))), Backend::Cuda);
    }

    #[test]
    fn the_log_calls_the_kernels_of_an_untested_generation_so() {
        let of = |gfx| {
            kernel_paths(&DeviceInfo { gfx: Some(ares_cuda::Gfx(gfx)), ..cuda_card(0, (0, 0)) })
        };
        assert_eq!(of(0x1201), "");
        assert!(of(0x1100).contains("testers") && of(0x1030).contains("testers"));
    }

    pub(in crate::load) fn vulkan_card(
        ordinal: u32,
        device_type: ares_vulkan::DeviceType,
    ) -> ares_vulkan::DeviceInfo {
        ares_vulkan::DeviceInfo {
            ordinal,
            name: format!("GPU {ordinal}"),
            vendor_id: 0x1002,
            device_id: 0,
            device_type,
            api_version: (1, 3, 0),
            driver_version: 0,
            total_memory: 16 << 30,
            pci: None,
            uuid: [ordinal as u8 + 1; 16],
            luid: None,
            driver_id: driver_id::MESA_RADV,
            storage_16bit: true,
            subgroup_size: 64,
            cooperative_matrix: Vec::new(),
            integer_dot_product: true,
        }
    }

    /// The log's line of a Vulkan device's widths: a required width with the range and the
    /// tile kernels apart (RADV on RDNA), or the driver's own width alone (NVIDIA).
    #[test]
    fn the_widths_of_a_vulkan_device_are_named_in_the_log() {
        let report = ares_vulkan::DeviceReport {
            driver_name: "radv".into(),
            driver_info: "Mesa 25.2.4".into(),
            subgroup_size: 64,
            subgroup_range: Some((32, 64)),
            required_subgroup: Some(64),
            tiles_at_32: true,
            shader_float16: true,
            shader_float64: true,
            cooperative_matrix: vec!["16x16x16 F16*F16+F32=F32".into()],
            device_faults: true,
            matrix_gate: ares_vulkan::MatrixGate::Checked(
                "RDNA4 through this driver is not known to compute them right: checked at load \
                 against the host"
                    .into(),
            ),
            unusable: None,
            quantized_unsupported: None,
            attention_unsupported: None,
            sampler_unsupported: None,
        };
        assert_eq!(
            kernel_widths(&report),
            "radv Mesa 25.2.4; subgroups of 64 required by every pipeline, a pipeline may \
             require 32 to 64, the tile kernels 32; cooperative matrices 16x16x16 F16*F16+F32=F32 \
             (RDNA4 through this driver is not known to compute them right: checked at load \
             against the host); device faults reported (VK_EXT_device_fault)"
        );
        let nvidia = ares_vulkan::DeviceReport {
            driver_name: "NVIDIA".into(),
            driver_info: "615.78".into(),
            subgroup_size: 32,
            subgroup_range: Some((32, 32)),
            required_subgroup: None,
            tiles_at_32: false,
            cooperative_matrix: Vec::new(),
            matrix_gate: ares_vulkan::MatrixGate::Absent,
            device_faults: false,
            ..report.clone()
        };
        assert_eq!(
            kernel_widths(&nvidia),
            "NVIDIA 615.78; subgroups of 32 (the driver's own); no cooperative matrices; no \
             device fault reports"
        );
        // A driver whose matrices the engine does not use says why, and names no shapes.
        let amdvlk = ares_vulkan::DeviceReport {
            cooperative_matrix: Vec::new(),
            matrix_gate: ares_vulkan::MatrixGate::Off(
                "AMDVLK reports them on every GPU, and the matrix units exist only from RDNA3 \
                 on; this GPU is RDNA2 (4 shapes reported)"
                    .into(),
            ),
            ..report
        };
        assert_eq!(
            kernel_widths(&amdvlk),
            "radv Mesa 25.2.4; subgroups of 64 required by every pipeline, a pipeline may \
             require 32 to 64, the tile kernels 32; cooperative matrices off: AMDVLK reports \
             them on every GPU, and the matrix units exist only from RDNA3 on; this GPU is \
             RDNA2 (4 shapes reported); device faults reported (VK_EXT_device_fault)"
        );
    }

    /// The log's line of how a device takes host memory: AMD's driver by name and reason, the
    /// test switch on an NVIDIA card, and imports where the driver takes them.
    #[test]
    fn the_host_memory_line_names_the_driver_and_why() {
        use ares_vulkan::{AllocateWhy, HostRule};
        assert_eq!(
            host_rule_line(
                HostRule::Allocate(AllocateWhy::AmdDriver(3)),
                driver_id::MESA_RADV,
                u32::MAX
            ),
            "the driver's own memory, in pieces, for the tier of experts and K and V beyond VRAM \
             (RADV): AMD's driver (driver id 3) faults imported host pages in again at every \
             submission"
        );
        assert_eq!(
            host_rule_line(
                HostRule::Allocate(AllocateWhy::TestSwitch),
                driver_id::NVIDIA_PROPRIETARY,
                u32::MAX
            ),
            "the driver's own memory, in pieces, for the tier of experts and K and V beyond VRAM \
             (NVIDIA's driver): ARES_TEST_VULKAN_HOST_PAGES=allocated"
        );
        assert_eq!(
            host_rule_line(HostRule::Import, driver_id::NVIDIA_PROPRIETARY, u32::MAX),
            "host pages imported in place (the tier of experts and K and V beyond VRAM are the \
             process's own pages)"
        );
        // A small limit on allocations is said; the usual one (4 billion) is not.
        assert!(
            host_rule_line(
                HostRule::Allocate(AllocateWhy::AmdDriver(2)),
                driver_id::AMD_OPEN_SOURCE,
                4096
            )
            .ends_with(
                "(AMDVLK): AMD's driver (driver id 2) faults imported host pages in again \
                        at every submission, at most 4096 allocations"
            )
        );
        assert_eq!(driver_name(1234), "driver 1234");
    }

    #[test]
    fn devices_are_ordered_by_their_rate_and_a_tie_keeps_the_drivers_order() {
        let gb = |r: f64| Some(r * 1e9);
        // The second is faster by more than a tie: it goes first.
        assert_eq!(by_rate(&[gb(360.0), gb(500.0)]), [1, 0]);
        // Within 5 % the driver's order stays.
        assert_eq!(by_rate(&[gb(480.0), gb(500.0)]), [0, 1]);
        // A device not measured goes last; three devices sort as a whole.
        assert_eq!(by_rate(&[None, gb(100.0), gb(900.0)]), [2, 1, 0]);
        assert_eq!(by_rate(&[gb(300.0), gb(900.0), gb(600.0)]), [1, 2, 0]);
        let mut items = ['a', 'b', 'c', 'd'];
        apply_order(&[2, 0, 3, 1], &mut items);
        assert_eq!(items, ['c', 'a', 'd', 'b']);
        let mut items = ['a', 'b', 'c'];
        apply_order(&[1, 2, 0], &mut items);
        assert_eq!(items, ['b', 'c', 'a']);
    }

    /// Vulkan names follow llama.cpp's list (ggml-vulkan's `ggml_vk_instance_init`): only
    /// discrete and integrated GPUs with 16-bit storage, one device per GPU (the driver llama.cpp
    /// ranks higher; a device that replaces another goes to the end), and the first device
    /// when none is taken. `--devices Vulkan1` picks the device llama.cpp calls so.
    #[test]
    fn vulkan_names_follow_llama_cpps_list() {
        use ares_vulkan::DeviceType::{Discrete, Integrated, Virtual};
        use driver_id::{AMD_OPEN_SOURCE, MESA_RADV, NVIDIA_PROPRIETARY};
        let card = |ordinal: u32, kind, uuid: u8, driver: i32| ares_vulkan::DeviceInfo {
            uuid: [uuid; 16],
            driver_id: driver,
            ..vulkan_card(ordinal, kind)
        };
        // A plain machine: the loader's order.
        let plain = [card(0, Discrete, 1, MESA_RADV), card(1, Integrated, 2, MESA_RADV)];
        assert_eq!(llama_places(&plain), [LlamaPlace::Named(0), LlamaPlace::Named(1)]);
        // A virtual GPU first and a card without 16-bit storage are left out.
        let mut old = card(2, Discrete, 3, MESA_RADV);
        old.storage_16bit = false;
        let known = [card(0, Virtual, 9, 0), card(1, Discrete, 1, MESA_RADV), old];
        assert_eq!(
            llama_places(&known),
            [LlamaPlace::NotAGpu, LlamaPlace::Named(0), LlamaPlace::No16BitStorage]
        );
        // One AMD card through AMDVLK then RADV, and a second card: RADV is kept and moves to
        // the end, so the second card is Vulkan0.
        let known = [
            card(0, Discrete, 1, AMD_OPEN_SOURCE),
            card(1, Discrete, 2, MESA_RADV),
            card(2, Discrete, 1, MESA_RADV),
        ];
        assert_eq!(
            llama_places(&known),
            [LlamaPlace::SameGpuAs(2), LlamaPlace::Named(0), LlamaPlace::Named(1)]
        );
        assert!(LlamaPlace::SameGpuAs(2).why_left_out(&known).contains("Vulkan1"));
        // The other way round the first stays, and the second driver is left out.
        let nvidia = |ordinal, driver| ares_vulkan::DeviceInfo {
            vendor_id: 0x10de,
            ..card(ordinal, Discrete, 7, driver)
        };
        let known = [nvidia(0, NVIDIA_PROPRIETARY), nvidia(1, driver_id::MESA_NVK)];
        assert_eq!(llama_places(&known), [LlamaPlace::Named(0), LlamaPlace::SameGpuAs(0)]);
        // The same LUID is the same GPU too.
        let mut a = card(0, Discrete, 1, MESA_RADV);
        let mut b = card(1, Discrete, 2, driver_id::MESA_DOZEN);
        (a.luid, b.luid) = (Some([5; 8]), Some([5; 8]));
        assert_eq!(llama_places(&[a, b]), [LlamaPlace::Named(0), LlamaPlace::SameGpuAs(0)]);
        // No GPU at all: the first device.
        let known = [card(0, Virtual, 1, 0), card(1, Virtual, 2, 0)];
        assert_eq!(llama_places(&known), [LlamaPlace::Named(0), LlamaPlace::NotAGpu]);

        // `--devices` by name takes llama.cpp's places, by number the loader's.
        let known = [
            card(0, Discrete, 1, AMD_OPEN_SOURCE),
            card(1, Discrete, 2, MESA_RADV),
            card(2, Discrete, 1, MESA_RADV),
        ];
        let mut options = LoadOptions::new("m.gguf");
        options.devices = Some(vec![1, 0]);
        options.device_backend = Some(Backend::Vulkan);
        assert_eq!(vulkan_ordinals(&options, &known).unwrap(), [2, 1]);
        options.devices = Some(vec![2]);
        let refused = vulkan_ordinals(&options, &known).unwrap_err().to_string();
        assert!(
            refused.contains("no Vulkan2") && refused.contains("Vulkan0, Vulkan1"),
            "{refused}"
        );
        options.device_backend = None;
        options.devices = Some(vec![0]);
        assert_eq!(vulkan_ordinals(&options, &known).unwrap(), [0]);
        // Without `--devices`, the second driver of a GPU is not taken.
        options.devices = None;
        assert_eq!(vulkan_ordinals(&options, &known).unwrap(), [1, 2]);
    }

    /// `--devices` fixes the order; without it, `--shares` and given shares of the attention
    /// heads keep the driver's order, since each share belongs to the device at its place there.
    /// Only a load that names none of them is ordered by the measured rate.
    #[test]
    fn shares_keep_the_drivers_order_and_only_a_load_without_them_is_measured() {
        let mut options = LoadOptions::new("m.gguf");
        assert_eq!(fixed_order(&options), None);
        options.shares = Some(vec![0.7, 0.3]);
        assert_eq!(fixed_order(&options), Some("the driver's order, which --shares follows"));
        options.shares = None;
        options.attention = AttentionShares::Given(vec![0.5, 0.5]);
        assert!(fixed_order(&options).unwrap().contains("attention heads"));
        options.devices = Some(vec![1, 0]);
        options.shares = Some(vec![0.7, 0.3]);
        assert_eq!(fixed_order(&options), Some("as --devices names them"));
    }

    /// Without `--devices`, an integrated or virtual GPU next to a discrete one is left out;
    /// with no discrete one, or named, it is taken.
    #[test]
    fn a_vulkan_load_prefers_the_discrete_gpus() {
        use ares_vulkan::DeviceType::{Discrete, Integrated, Virtual};
        let known = [vulkan_card(0, Integrated), vulkan_card(1, Discrete), vulkan_card(2, Virtual)];
        assert_eq!(preferred(&known, &[0, 1, 2], false), [1]);
        assert_eq!(preferred(&known, &[0, 1, 2], true), [0, 1, 2]);
        assert_eq!(preferred(&known, &[0, 2], false), [0, 2]);
        let two = [vulkan_card(0, Discrete), vulkan_card(1, Integrated), vulkan_card(2, Discrete)];
        assert_eq!(preferred(&two, &[0, 1, 2], false), [0, 2]);
    }

    /// A device that cannot run the model is skipped while another remains, and the load is
    /// refused with every reason when none does.
    #[test]
    fn devices_that_cannot_run_are_skipped_while_one_remains() {
        let tried = vec![Err("device 0: no".to_owned()), Ok(1), Ok(2)];
        assert_eq!(survivors(tried).unwrap(), [1, 2]);
        let tried: Vec<Result<u32, String>> =
            vec![Err("device 0: no".to_owned()), Err("device 1: neither".to_owned())];
        assert_eq!(survivors(tried).unwrap_err().to_string(), "device 0: no\ndevice 1: neither");
    }

    /// The load log names a Turing card's kernels as its Turing paths, not tuned there, and
    /// every card's in a test build of those paths.
    #[test]
    fn the_log_names_the_turing_paths() {
        assert!(kernel_paths(&cuda_card(0, (7, 5))).contains("Turing paths"));
        assert_eq!(
            kernel_paths(&cuda_card(0, (8, 9))).contains("a test build"),
            ares_cuda::TURING_PATHS
        );
        assert_eq!(cuda_card(0, (7, 5)).class_name(), "Turing (7.5, RTX 20, GTX 16)");
    }

    /// A device of a class this build does not run is skipped while another
    /// remains and refused when none does, for every device and for `--devices`.
    #[test]
    fn devices_of_a_class_this_build_does_not_run_are_skipped() {
        // No build has code for 7.0 or 6.1: `build.rs` builds nothing below 7.5. One without the
        // CUDA toolkit runs no class at all.
        let Some(&runs) = ares_cuda::BUILT_CLASSES.first() else { return };
        let known =
            [cuda_card(0, (7, 0)), cuda_card(1, runs), cuda_card(2, (6, 1)), cuda_card(3, runs)];
        assert_eq!(runnable(&known, &[0, 1, 2, 3]).unwrap(), [1, 3]);
        assert_eq!(runnable(&known, &[2, 3]).unwrap(), [3]);
        assert_eq!(runnable(&known, &[1]).unwrap(), [1]);
        let refused = runnable(&known, &[0]).unwrap_err().to_string();
        assert!(refused.starts_with("device 0 (Card 0) has compute capability 7.0"), "{refused}");
        assert!(refused.contains("through the Vulkan backend"), "{refused}");
        let refused = runnable(&known, &[2, 0]).unwrap_err().to_string();
        let lines: Vec<&str> = refused.lines().collect();
        assert_eq!(lines.len(), 2, "{refused}");
        assert!(lines[0].starts_with("device 2 (Card 2) has compute capability 6.1"), "{refused}");
        assert!(lines[1].starts_with("device 0 (Card 0) has compute capability 7.0"), "{refused}");
    }
}
