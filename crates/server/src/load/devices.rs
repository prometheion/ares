//! The devices of a load: which the operator named or the driver reports,
//! what each is and has free, how they reach each other, and which one runs
//! the image tower. Facts the devices and Linux report; nothing is measured.

use ares_core::units::Bytes;
use ares_cuda::{Device, DeviceInfo, MemInfo, Wait};
use ares_model::qwen3vl;

use super::{LoadError, join, refuse};
use crate::plan::{Backend, LoadOptions};

/// A device the server opened, of either backend, with its facts in the words of the CUDA
/// layer, which the plan reads ([`DeviceInfo`]): on Vulkan what the loader reports, the
/// multiprocessors as many as the attention kernels measured to run at once, and no compute
/// capability, memory interface or caches (unknown there).
#[derive(Clone, Debug)]
pub(crate) enum Opened {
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
            Opened::Cuda(_) => "CUDA",
            Opened::Vulkan(..) => "Vulkan",
        }
    }

    /// Its name across backends, as `--devices` takes it and llama.cpp names devices: `CUDA0`,
    /// `Vulkan1`.
    pub(crate) fn name(&self) -> String {
        match self {
            Opened::Cuda(_) => Backend::Cuda.device_name(self.ordinal()),
            Opened::Vulkan(..) => Backend::Vulkan.device_name(self.ordinal()),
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

    /// Whether the device is an NVIDIA GPU: every CUDA device, and a Vulkan device of that
    /// vendor (PCI vendor id 0x10de).
    pub(crate) fn nvidia(&self) -> bool {
        match self {
            Opened::Cuda(_) => true,
            Opened::Vulkan(device, _) => device.info().vendor_id == 0x10de,
        }
    }

    /// The CUDA device, for what runs on CUDA only; `None` on Vulkan.
    pub(crate) fn cuda(&self) -> Option<&Device> {
        match self {
            Opened::Cuda(device) => Some(device),
            Opened::Vulkan(..) => None,
        }
    }
}

/// The devices of this machine as `ares --list-devices` prints them, one line each: the name
/// `--devices` and `--draft-device` take (`CUDA0`, `Vulkan1`, as llama.cpp names devices), the
/// backend, the GPU's name, its memory (and what is free where NVML says, on NVIDIA cards),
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
    match ares_cuda::devices() {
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
    match ares_vulkan::devices() {
        Ok(known) if known.is_empty() => out.push_str("Vulkan: the loader reports no device\n"),
        Ok(known) => {
            for info in &known {
                let pci = info.pci.map(|p| (p.domain, p.bus, p.device));
                let nvidia = info.vendor_id == 0x10de;
                let memory = match info.device_type {
                    ares_vulkan::DeviceType::Integrated => "unified (the system's memory)",
                    _ => "own memory",
                };
                out.push_str(&format!(
                    "{:<9} Vulkan  {} ({:?}): {}{}, {memory}{}\n",
                    Backend::Vulkan.device_name(info.ordinal),
                    info.name,
                    info.device_type,
                    Bytes(info.total_memory),
                    if nvidia { free_of(pci) } else { String::new() },
                    displays_of(pci),
                ));
            }
        }
        Err(error) => out.push_str(&format!("Vulkan: {error}\n")),
    }
    out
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
    tracing::info!("backend: {}, {why}", backend_name(backend));
    Ok(backend)
}

/// [`backend`], and why.
pub(crate) fn backend_of(options: &LoadOptions) -> Result<(Backend, String), LoadError> {
    match (options.backend, options.device_backend) {
        (Some(asked), Some(named)) if asked != named => {
            return Err(refuse(format!(
                "--devices names {} devices and --backend {}: a model's devices run on one \
                 backend",
                named.device_prefix(),
                backend_name(asked).to_lowercase()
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
    let library_named = std::env::var_os(ares_cuda::LIBRARY_ENV).is_some();
    let (backend, why) = default_backend(ares_cuda::devices(), library_named).map_err(refuse)?;
    Ok((backend, format!("since {why}")))
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "CUDA",
        Backend::Vulkan => "Vulkan",
    }
}

/// The backend of a load the operator named none for, from what the CUDA driver reported, and
/// why. CUDA where the driver reports a device of a class this build runs. Vulkan, which runs
/// every other GPU, where there is no CUDA driver (no library, and [`ares_cuda::LIBRARY_ENV`]
/// names none), no CUDA device, or none of a class this build runs (a build without the CUDA
/// toolkit runs none). Any other failure of the driver refuses the load with its error: a CUDA
/// driver that is there and fails (cuInit, a library that does not match the kernel module, a
/// named library that does not load) is not turned into the slower backend in silence.
pub(crate) fn default_backend(
    cuda: ares_cuda::Result<Vec<DeviceInfo>>,
    library_named: bool,
) -> Result<(Backend, String), String> {
    /// The driver's code for "no CUDA-capable device is detected".
    const NO_DEVICE: i32 = 100;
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
                "this build has no CUDA kernels (built without the CUDA toolkit)".to_owned()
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
        Err(error @ ares_cuda::Error::LibraryNotFound(_)) if !library_named => {
            Ok((Backend::Vulkan, format!("there is no CUDA driver ({error})")))
        }
        Err(error) if error.code() == Some(NO_DEVICE) => {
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
        Backend::Cuda => hold_cuda_devices(options)?,
        Backend::Vulkan => hold_vulkan_devices(options)?,
    };
    order_by_role(options.devices.is_some(), &mut ordinals, &mut held);
    Ok((ordinals, held))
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
fn measured_rate(held: &Held) -> Option<f64> {
    let rate = match &held.device {
        Opened::Cuda(device) => copy_rate::<ares_gpu::Cuda>(device),
        Opened::Vulkan(device, _) => copy_rate::<ares_gpu::Vulkan>(device),
    };
    match rate {
        Ok(rate) if rate > 0.0 => Some(rate),
        Ok(_) => None,
        Err(error) => {
            tracing::warn!("{}: its copy rate was not measured: {error}", held.name());
            None
        }
    }
}

/// The order of the held devices, which gives their roles: the first is the main device (a
/// model on one device of several goes there; with `--split tensor` and `--devices` a mixture's
/// mixer), and a split by layers follows the order. `--devices` gives the order as it names the devices; without it the devices are ordered
/// by their copy rate measured at load ([`copy_rate`]), the fastest first, where one is faster by
/// more than [`RATE_TIE`] (a tie keeps the driver's order). The log names each device's place and
/// why.
fn order_by_role(named: bool, ordinals: &mut [u32], held: &mut [Held]) {
    if held.len() < 2 {
        return;
    }
    let rates: Vec<Option<f64>> = held.iter().map(measured_rate).collect();
    let order = if named { (0..held.len()).collect() } else { by_rate(&rates) };
    let why = if named {
        "as --devices names them".to_owned()
    } else if order.iter().enumerate().all(|(i, at)| i == *at) {
        "the fastest by the copy rate measured at load first; the driver's order is that order"
            .to_owned()
    } else {
        "the fastest by the copy rate measured at load first".to_owned()
    };
    apply_order(&order, ordinals);
    apply_order(&order, held);
    let rates: Vec<Option<f64>> = order.iter().map(|&i| rates[i]).collect();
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

/// The ordinals `options` names among `known` (all of them when it names none), checked.
fn named(options: &LoadOptions, known: &[u32]) -> Result<Vec<u32>, LoadError> {
    let ordinals: Vec<u32> = match &options.devices {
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
            list.clone()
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

/// The CUDA devices a load with `options` would use: those it names, or all, of
/// the classes this build runs. The same rule as the load's own, without opening
/// a device and without a word in the log.
pub(crate) fn usable_cuda(options: &LoadOptions) -> Result<Vec<DeviceInfo>, LoadError> {
    let known = ares_cuda::devices()?;
    if known.is_empty() {
        return Err(refuse("the driver reports no CUDA device"));
    }
    let ordinals = named(options, &known.iter().map(|info| info.ordinal).collect::<Vec<_>>())?;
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
    Ok(used)
}

/// The Vulkan devices a load with `options` would use, as [`usable_cuda`].
pub(crate) fn usable_vulkan(
    options: &LoadOptions,
) -> Result<Vec<ares_vulkan::DeviceInfo>, LoadError> {
    let known = ares_vulkan::devices().map_err(ares_gpu::Error::from)?;
    if known.is_empty() {
        return Err(refuse("the Vulkan loader reports no device"));
    }
    let ordinals = named(options, &known.iter().map(|info| info.ordinal).collect::<Vec<_>>())?;
    let used = preferred(&known, &ordinals, options.devices.is_some());
    Ok(known.into_iter().filter(|info| used.contains(&info.ordinal)).collect())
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
    if super::vram::capped() {
        return Err(refuse(
            "--vram caps what NVML counts for the process on a CUDA device; it is not built for \
             Vulkan devices yet",
        ));
    }
    let known = ares_vulkan::devices().map_err(ares_gpu::Error::from)?;
    if known.is_empty() {
        return Err(refuse("the Vulkan loader reports no device"));
    }
    tracing::info!("Vulkan: {} device(s); the devices run through the Vulkan backend", known.len());
    super::placement::watch_allocations();
    let ordinals = named(options, &known.iter().map(|info| info.ordinal).collect::<Vec<_>>())?;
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
    // What the attention's planner aims for on a device is measured when its kernels load
    // (Vulkan reports no count of multiprocessors): the plan reads it as CUDA's
    // multiprocessors, which its planner aims three blocks at.
    let open = |ordinal: u32| -> ares_vulkan::Result<(ares_vulkan::Device, u32)> {
        let device = ares_vulkan::Device::open(ordinal)?;
        let attention = ares_vulkan::AttentionKernels::load(&device)?;
        // The streams of the steps take the timestamps of the step profile (`--step-profile`).
        // A device whose queue writes no timestamps serves all the same: its profile lines
        // have the host's side only.
        if let Err(error) = device.profile_streams(options.step_profile.is_some()) {
            tracing::warn!(
                "Vulkan device {ordinal}: the step profile has no device times for it: {error}"
            );
        }
        Ok((device, attention.plan_config().target_blocks))
    };
    let opened = survivors(
        ordinals
            .iter()
            .map(|&ordinal| {
                open(ordinal).map_err(|error| format!("Vulkan device {ordinal}: {error}"))
            })
            .collect(),
    )?;
    let ordinals = opened.iter().map(|(device, _)| device.info().ordinal).collect();
    let reports = ares_vulkan::device_reports().unwrap_or_default();
    let mut held = Vec::new();
    for (device, target_blocks) in opened {
        if let Some(report) = reports.get(device.info().ordinal as usize) {
            tracing::info!("device {}: {}", device.info().ordinal, kernel_widths(report));
        }
        let info = device.info();
        let facts = DeviceInfo {
            ordinal: info.ordinal,
            name: info.name.clone(),
            uuid: info.uuid,
            compute_capability: (0, 0),
            total_memory: info.total_memory,
            pci: info.pci.map_or(ares_cuda::PciAddress { domain: 0, bus: 0, device: 0 }, |p| {
                ares_cuda::PciAddress { domain: p.domain, bus: p.bus, device: p.device }
            }),
            multiprocessors: target_blocks.div_ceil(3).max(1),
            memory_bus_width_bits: 0,
            memory_clock_khz: 0,
            max_shared_per_block_optin: 0,
            l2_cache_bytes: 0,
        };
        let device = Opened::Vulkan(device, Box::new(facts));
        let memory = device.mem_info()?;
        let room = device.room()?;
        let limit =
            "all it has free by the driver's budget (Vulkan: no reserve and no cap yet)".to_owned();
        let usage = match &device {
            Opened::Vulkan(device, _) => device.own_usage(),
            Opened::Cuda(_) => None,
        };
        let others = usage.map(|own| Elsewhere {
            others: held_by_others(memory.total, memory.free, own),
            process: own,
        });
        held.push(Held { device, free: memory.free, room, limit, own: None, usage, others });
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
    let matrices = match report.cooperative_matrix.len() {
        0 => "no cooperative matrices".to_owned(),
        _ => format!("cooperative matrices {}", report.cooperative_matrix.join(", ")),
    };
    format!("{} {}; {width}{range}{tiles}; {matrices}", report.driver_name, report.driver_info)
}

/// [`hold_devices`] on CUDA.
fn hold_cuda_devices(options: &LoadOptions) -> Result<(Vec<u32>, Vec<Held>), LoadError> {
    let known = ares_cuda::devices()?;
    if known.is_empty() {
        return Err(refuse("the driver reports no CUDA device"));
    }
    if let Ok((major, minor)) = ares_cuda::driver_version() {
        tracing::info!(
            "CUDA driver {major}.{minor}, {} device(s){}",
            known.len(),
            match std::env::var_os(ares_cuda::LIBRARY_ENV) {
                Some(path) =>
                    format!(", library {} ({})", path.to_string_lossy(), ares_cuda::LIBRARY_ENV),
                None => String::new(),
            }
        );
    }
    let ordinals = named(options, &known.iter().map(|info| info.ordinal).collect::<Vec<_>>())?;
    let ordinals = runnable(&known, &ordinals)?;
    let mut held = Vec::new();
    for ordinal in &ordinals {
        let device = Device::open(*ordinal, Wait::Block)?;
        let limit = super::vram::limit(&device)?;
        let free = device.mem_info()?.free;
        let room = device.room()?;
        let own = ares_cuda::device_use(device.info().pci).ok().map(|u| u.own);
        held.push(Held {
            device: Opened::Cuda(device),
            free,
            room,
            limit,
            own,
            usage: None,
            others: None,
        });
        describe(&held[held.len() - 1]);
    }
    Ok((ordinals, held))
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

/// The rate of a device's link to its slot, as Linux reports it: transfers per
/// second times lanes (only its ratio between devices is used).
fn link_rate(info: &DeviceInfo) -> Option<f64> {
    let base = format!("/sys/bus/pci/devices/{}", info.pci);
    let read = |name: &str| std::fs::read_to_string(format!("{base}/{name}")).ok();
    let speed: f64 = read("current_link_speed")?.split_whitespace().next()?.parse().ok()?;
    let width: f64 = read("current_link_width")?.trim().parse().ok()?;
    Some(speed * width)
}

/// The link of a device to its slot, as Linux reports it.
fn pci_link(info: &DeviceInfo) -> Option<String> {
    let base = format!("/sys/bus/pci/devices/{}", info.pci);
    let read = |name: &str| {
        std::fs::read_to_string(format!("{base}/{name}")).ok().map(|s| s.trim().to_owned())
    };
    Some(format!("{} x{}", read("current_link_speed")?, read("current_link_width")?))
}

/// The bound on a device's memory bandwidth that it reports, in bits per
/// second: only its ratio between devices is used.
pub(crate) fn bandwidth(info: &DeviceInfo) -> f64 {
    f64::from(info.memory_bus_width_bits) * f64::from(info.memory_clock_khz) * 1e3
}

pub(crate) fn describe(held: &Held) {
    let info = held.device.info();
    if held.device.cuda().is_none() {
        tracing::info!(
            "device {}: {} on {}, {} of {} free{}, {} work-groups at once (measured), PCI \
             {}{}; {}: a plan may take {}",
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
            info.multiprocessors,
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
        "device {}: {} on {}, compute capability {}.{}, {} of {} free, memory interface {} bit \
         at {} MHz, PCI {}{}; {}: a plan may take {}",
        info.ordinal,
        info.name,
        held.device.backend(),
        info.compute_capability.0,
        info.compute_capability.1,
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

/// Says how the devices of a split reach each other. This is the rule of
/// `ares_cuda::Mesh::new`: the direct route when every pair has peer access.
pub(crate) fn describe_links(held: &[Held]) -> Result<(), LoadError> {
    if held.len() < 2 {
        return Ok(());
    }
    let mut all = true;
    for a in held {
        for b in held {
            let (from, to) = (a.device.ordinal(), b.device.ordinal());
            if from != to {
                let (access, rank) = ares_cuda::peer_access(from, to)?;
                all &= access;
                tracing::info!(
                    "link {from} -> {to}: {}",
                    if access {
                        format!("peer access (the driver's rank of the link: {rank})")
                    } else {
                        "no peer access".to_owned()
                    }
                );
            }
        }
    }
    if all {
        tracing::info!("the devices exchange directly, from device to device");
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
    /// The bound on its memory bandwidth ([`bandwidth`]).
    pub(crate) bandwidth: f64,
    /// All the memory it has.
    pub(crate) total: u64,
    /// What other programs and this process held of it, where the driver says ([`Held::others`]).
    pub(crate) others: Option<Elsewhere>,
    /// The most bytes of one buffer it makes ([`Opened::largest_buffer`]); `u64::MAX` where
    /// that is not known (a device the plan did not open).
    pub(crate) largest_buffer: u64,
}

/// The facts of each of `held`, in their order.
pub(crate) fn facts(held: &[Held]) -> Vec<DeviceFacts> {
    let of = |h: &Held| {
        let info = h.device.info();
        DeviceFacts {
            ordinal: info.ordinal,
            room: h.room,
            multiprocessors: info.multiprocessors,
            bandwidth: bandwidth(info),
            total: info.total_memory,
            others: h.others,
            largest_buffer: h.device.largest_buffer(),
        }
    };
    held.iter().map(of).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn cuda_card(ordinal: u32, compute_capability: (u32, u32)) -> DeviceInfo {
        DeviceInfo {
            ordinal,
            name: format!("Card {ordinal}"),
            uuid: [0; 16],
            compute_capability,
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
        let missing = || ares_cuda::Error::LibraryNotFound("libcuda.so.1: not found".to_owned());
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
        let old = ares_cuda::Error::MissingSymbol("cuMemMap");
        let refused = default_backend(Err(old), false).unwrap_err();
        assert!(refused.contains("cuMemMap"), "{refused}");
        // The devices the driver reports.
        let (backend, why) = default_backend(Ok(Vec::new()), false).unwrap();
        assert_eq!((backend, why.as_str()), (Backend::Vulkan, "the CUDA driver reports no device"));
        let (backend, why) = default_backend(Ok(vec![cuda_card(0, (7, 5))]), false).unwrap();
        assert_eq!(backend, Backend::Vulkan);
        if ares_cuda::BUILT_CLASSES.is_empty() {
            assert!(why.contains("without the CUDA toolkit"), "{why}");
        } else {
            assert!(why.contains("device 0 (Card 0, compute capability 7.5)"), "{why}");
            let runs = ares_cuda::BUILT_CLASSES[0];
            let both = vec![cuda_card(0, (7, 5)), cuda_card(1, runs)];
            assert_eq!(default_backend(Ok(both), true).unwrap().0, Backend::Cuda);
        }
    }

    fn vulkan_card(ordinal: u32, device_type: ares_vulkan::DeviceType) -> ares_vulkan::DeviceInfo {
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
            uuid: [0; 16],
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
            unusable: None,
            quantized_unsupported: None,
            attention_unsupported: None,
            sampler_unsupported: None,
        };
        assert_eq!(
            kernel_widths(&report),
            "radv Mesa 25.2.4; subgroups of 64 required by every pipeline, a pipeline may \
             require 32 to 64, the tile kernels 32; cooperative matrices 16x16x16 F16*F16+F32=F32"
        );
        let nvidia = ares_vulkan::DeviceReport {
            driver_name: "NVIDIA".into(),
            driver_info: "615.78".into(),
            subgroup_size: 32,
            subgroup_range: Some((32, 32)),
            required_subgroup: None,
            tiles_at_32: false,
            cooperative_matrix: Vec::new(),
            ..report
        };
        assert_eq!(
            kernel_widths(&nvidia),
            "NVIDIA 615.78; subgroups of 32 (the driver's own); no cooperative matrices"
        );
    }

    /// Without `--devices`, an integrated or virtual GPU next to a discrete one is left out;
    /// with no discrete one, or named, it is taken.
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

    /// A device of a class this build does not run is skipped while another
    /// remains and refused when none does, for every device and for `--devices`.
    #[test]
    fn devices_of_a_class_this_build_does_not_run_are_skipped() {
        // No build has code for 7.5 or 6.1: `build.rs` builds nothing below 8.0.
        let runs = ares_cuda::BUILT_CLASSES[0];
        let known =
            [cuda_card(0, (7, 5)), cuda_card(1, runs), cuda_card(2, (6, 1)), cuda_card(3, runs)];
        assert_eq!(runnable(&known, &[0, 1, 2, 3]).unwrap(), [1, 3]);
        assert_eq!(runnable(&known, &[2, 3]).unwrap(), [3]);
        assert_eq!(runnable(&known, &[1]).unwrap(), [1]);
        let refused = runnable(&known, &[0]).unwrap_err().to_string();
        assert!(refused.starts_with("device 0 (Card 0) has compute capability 7.5"), "{refused}");
        assert!(refused.contains("through the Vulkan backend"), "{refused}");
        let refused = runnable(&known, &[2, 0]).unwrap_err().to_string();
        let lines: Vec<&str> = refused.lines().collect();
        assert_eq!(lines.len(), 2, "{refused}");
        assert!(lines[0].starts_with("device 2 (Card 2) has compute capability 6.1"), "{refused}");
        assert!(lines[1].starts_with("device 0 (Card 0) has compute capability 7.5"), "{refused}");
    }
}
