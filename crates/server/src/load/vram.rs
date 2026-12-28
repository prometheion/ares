//! The VRAM the engine leaves on each device: the operator's cap
//! (`--vram`), or a reserve for other programs where the device shows the
//! need, and the line of the log that says what a plan may take there.
//!
//! The cap is the server's, for all loaded models together, and it counts
//! everything the driver counts for the process on the device (NVML on CUDA,
//! Linux's amdgpu driver on HIP; on Vulkan the largest count there is,
//! `ares_gpu::own_vram`). It is
//! checked once when the server starts and set on every device a load opens
//! (`ares_cuda::vram`, `ares_gpu::set_vulkan_vram_limit`), before anything is
//! planned there. A CUDA device without a cap gets the reserve its state asks
//! for at that moment (`ares_cuda::vram::reserve`); a Vulkan device keeps none, but one that
//! shares the system's memory has its part of that pool for a cap (`load/pool.rs`).

use std::sync::Mutex;

use ares_core::units::Bytes;
use ares_cuda::vram::{VramLimit, set_vram_limit};
use ares_cuda::{Device, Vendor};

use crate::plan::{Backend, BackendDevices, LoadOptions, VramCap};

use super::LoadError;
use super::pool::Pool;

/// The cap the server was started with.
static CAP: Mutex<Option<VramCap>> = Mutex::new(None);

/// Sets the server's cap (`None`: none), after checking it against the
/// devices of the backends `loads`, the models the server may load, run on
/// (none named: a load without options). On CUDA and HIP a cap needs a
/// count of what the process holds on a device: NVML's, or the amdgpu
/// driver's; on Vulkan there is always one (`ares_gpu::own_vram`). `Err` says why the cap cannot be.
pub fn set_vram_cap(cap: Option<VramCap>, loads: &[LoadOptions]) -> Result<(), String> {
    if let Some(cap) = &cap {
        let any = [LoadOptions::new("")];
        let loads = if loads.is_empty() { &any } else { loads };
        let devices = devices_of(loads, used_by, sizes_of).map_err(|e| format!("--vram: {e}"))?;
        for vendor in devices.iter().filter_map(|devices| devices.backend.vendor()) {
            ares_cuda::use_is_counted(vendor).map_err(|e| {
                let counter = match vendor {
                    Vendor::Nvidia => {
                        "NVML (libnvidia-ml.so.1, which comes with the NVIDIA driver)"
                    }
                    Vendor::Amd => "Linux's amdgpu driver",
                };
                format!("--vram needs {counter} to count what the engine holds on a device: {e}")
            })?;
        }
        cap.check(&devices).map_err(|why| format!("--vram: {why}"))?;
    }
    *CAP.lock().unwrap_or_else(|e| e.into_inner()) = cap;
    Ok(())
}

/// The devices of every backend that `loads` run on: `used` gives the backend of a load and the
/// numbers of the devices it may use, `sizes` the devices of a backend.
fn devices_of(
    loads: &[LoadOptions],
    used: impl Fn(&LoadOptions) -> Result<(Backend, Vec<u32>), LoadError>,
    sizes: impl Fn(Backend) -> Result<Vec<(u32, u64)>, LoadError>,
) -> Result<Vec<BackendDevices>, LoadError> {
    let mut found: Vec<BackendDevices> = Vec::new();
    for load in loads {
        let (backend, used) = used(load)?;
        let at = match found.iter().position(|known| known.backend == backend) {
            Some(at) => at,
            None => {
                found.push(BackendDevices { backend, sizes: sizes(backend)?, used: Vec::new() });
                found.len() - 1
            }
        };
        let all = &mut found[at].used;
        for ordinal in used {
            if !all.contains(&ordinal) {
                all.push(ordinal);
            }
        }
    }
    Ok(found)
}

/// The backend of a load with `options` and the driver's numbers of the devices it may use. Those
/// a load leaves out by itself are not among them: an integrated GPU beside a discrete one, the
/// second driver of a card, a CUDA or HIP device of a class this build does not run.
fn used_by(options: &LoadOptions) -> Result<(Backend, Vec<u32>), LoadError> {
    let (backend, _) = super::devices::backend_of(options)?;
    let used = match backend {
        Backend::Cuda | Backend::Hip => {
            let used = super::devices::usable_native(options, backend)?;
            used.iter().map(|info| info.ordinal).collect()
        }
        Backend::Vulkan => {
            super::devices::usable_vulkan(options)?.iter().map(|info| info.ordinal).collect()
        }
    };
    Ok((backend, used))
}

/// The number and the size of every device of `backend`: what a device has, the driver's own
/// reserve included where NVML (or the amdgpu driver) says it, which is the size the card is sold with and what an
/// operator names.
fn sizes_of(backend: Backend) -> Result<Vec<(u32, u64)>, LoadError> {
    let whole = |pci: Option<ares_cuda::PciAddress>, reported: u64| {
        let seen = pci.and_then(|pci| ares_cuda::device_use(pci).ok());
        seen.map_or(reported, |seen| seen.total.max(reported))
    };
    Ok(match backend {
        Backend::Cuda | Backend::Hip => super::no_gpu::native_devices(backend)?
            .iter()
            .map(|info| (info.ordinal, whole(Some(info.pci), info.total_memory)))
            .collect(),
        Backend::Vulkan => ares_vulkan::devices()
            .map_err(ares_gpu::Error::from)?
            .iter()
            .map(|info| {
                let pci = info.pci.map(|p| {
                    let (domain, bus, device) = (p.domain, p.bus, p.device);
                    ares_cuda::PciAddress { domain, bus, device }
                });
                (info.ordinal, whole(pci, info.total_memory))
            })
            .collect(),
    })
}

/// The cap as the server was started with it, in words: part of what a measurement on these
/// devices is kept for.
pub(crate) fn cap_said() -> String {
    format!("{:?}", CAP.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The cap of device `ordinal`.
pub(super) fn cap_of(ordinal: u32) -> Option<u64> {
    CAP.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|cap| cap.of(ordinal))
}

/// What a plan may take of the device `info` when nothing of this process is
/// on it, by what NVML reports and without opening it: under the cap, or
/// beside the reserve its state asks for now. Without NVML all the driver says
/// it has.
pub(crate) fn room_before(info: &ares_cuda::DeviceInfo) -> u64 {
    let (reserve, seen) = ares_cuda::vram::reserve_of(info.pci, info.total_memory);
    let free = seen.map_or(info.total_memory, |u| u.free + u.own).min(info.total_memory);
    match cap_of(info.ordinal) {
        Some(cap) => free.min(cap),
        None => free.saturating_sub(reserve.bytes),
    }
}

/// What a plan may take of each CUDA or HIP device a load with `options` would use, read now
/// without opening a device ([`room_before`]): ordinals and bytes. `None` where it cannot be read:
/// a load on Vulkan, or no NVML. A failed load with a drafter is set against what its devices held
/// before it (`drafters::Blame`, #302).
pub(crate) fn rooms(options: &LoadOptions) -> Option<Vec<(u32, u64)>> {
    let (backend, _) = super::devices::backend_of(options).ok()?;
    ares_cuda::use_is_counted(backend.vendor()?).ok()?;
    let used = super::devices::usable_native(options, backend).ok()?;
    Some(used.iter().map(|info| (info.ordinal, room_before(info))).collect())
}

/// What a plan may take of a Vulkan device of `total` bytes that is not open, when nothing else
/// is on it: all of it, or what the cap leaves.
pub(crate) fn vulkan_room_before(ordinal: u32, total: u64) -> u64 {
    cap_of(ordinal).map_or(total, |cap| total.min(cap))
}

/// The limit of a Vulkan device of `own` bytes the process holds there already: `own` plus the
/// device's part of `pool` where its memory is the system's, else `cap` (`--vram`).
fn vulkan_limit(cap: Option<u64>, own: u64, pool: Option<&Pool>) -> Option<u64> {
    match pool {
        Some(pool) => Some(own + pool.device()),
        None => cap,
    }
}

/// Sets what the engine leaves on the Vulkan device `device` (its cap, if it has one), and
/// returns the words of the log for it: whose count the cap goes by, and what that covers. A
/// device that shares the system's memory (`pool`) has its part of that pool for a cap, also when
/// `--vram` names one.
pub(crate) fn limit_vulkan(device: &ares_vulkan::Device, pool: Option<&Pool>) -> String {
    let cap = cap_of(device.ordinal());
    let own = ares_gpu::own_vram(device);
    let limit = |limit: Option<u64>| {
        ares_gpu::set_vulkan_vram_limit(device.ordinal(), limit.map(VramLimit::Cap));
    };
    if let (None, Some(pool)) = (cap, pool) {
        // The cap counts what the process holds there already.
        limit(vulkan_limit(cap, own.bytes, Some(pool)));
        return format!(
            "its part of the RAM it shares with the host, {}; {} stay for what the engine \
             page-locks (--ram names that part, --vram this one)",
            Bytes(pool.device()),
            Bytes(pool.host)
        );
    }
    limit(vulkan_limit(cap, own.bytes, pool));
    match cap {
        Some(cap) => {
            let tighter = pool.filter(|pool| pool.device() < cap.saturating_sub(own.bytes)).map_or(
                String::new(),
                |pool| {
                    format!(
                        "; of the pool of {} it shares with the host its part is {}, and {} stay \
                         for what the engine page-locks",
                        Bytes(pool.bytes),
                        Bytes(pool.device()),
                        Bytes(pool.host)
                    )
                },
            );
            format!(
                "a cap of {} (--vram), of which the engine holds {} there already ({}){tighter}",
                Bytes(cap),
                Bytes(own.bytes),
                own.count.covers()
            )
        }
        None => "all it has free by the driver's budget (no cap, and Vulkan keeps no reserve)"
            .to_owned(),
    }
}

/// Sets what the engine leaves on `device`, its cap or the reserve its state
/// asks for now, and returns the words of the log for it.
pub(crate) fn limit(device: &Device) -> Result<String, ares_cuda::Error> {
    let info = device.info();
    let ordinal = info.ordinal;
    match cap_of(ordinal) {
        Some(cap) => {
            set_vram_limit(ordinal, Some(VramLimit::Cap(cap)));
            let own = ares_cuda::device_use(info.pci)?.own;
            Ok(format!(
                "a cap of {} (--vram), of which the engine holds {} there already",
                Bytes(cap),
                Bytes(own),
            ))
        }
        None => {
            let (reserve, _) = ares_cuda::vram::reserve_of(info.pci, info.total_memory);
            set_vram_limit(ordinal, Some(VramLimit::Reserve(reserve.bytes)));
            Ok(match reserve.bytes {
                0 => format!("no reserve: {}", reserve.why),
                bytes => {
                    format!("a reserve of {} for other programs: {}", Bytes(bytes), reserve.why)
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_vulkan::DeviceType;

    const GIB: u64 = 1 << 30;

    /// A desktop with a card of 16 GiB and the integrated GPU of its processor, the integrated
    /// one first or last in the loader's order.
    fn desktop(integrated_first: bool) -> Vec<ares_vulkan::DeviceInfo> {
        use super::super::devices::tests::vulkan_card;
        let sized = |ordinal, kind, gib| ares_vulkan::DeviceInfo {
            total_memory: gib * GIB,
            ..vulkan_card(ordinal, kind)
        };
        match integrated_first {
            true => vec![sized(0, DeviceType::Integrated, 5), sized(1, DeviceType::Discrete, 16)],
            false => vec![sized(0, DeviceType::Discrete, 16), sized(1, DeviceType::Integrated, 5)],
        }
    }

    fn on(backend: Backend, devices: Option<Vec<u32>>) -> LoadOptions {
        LoadOptions { backend: Some(backend), devices, ..LoadOptions::new("") }
    }

    /// The check of a cap on a machine with the Vulkan devices `vulkan` and two CUDA cards of 12
    /// GiB, for a server with `loads`.
    fn check(
        cap: &str,
        loads: &[LoadOptions],
        vulkan: &[ares_vulkan::DeviceInfo],
    ) -> Result<(), String> {
        let used = |load: &LoadOptions| {
            let backend = load.backend.expect("the tests name one");
            Ok(match backend {
                Backend::Cuda | Backend::Hip => {
                    (backend, load.devices.clone().unwrap_or_else(|| vec![0, 1]))
                }
                Backend::Vulkan => {
                    let used = super::super::devices::usable_vulkan_of(load, vulkan)?;
                    (backend, used.iter().map(|info| info.ordinal).collect())
                }
            })
        };
        let sizes = |backend| {
            Ok(match backend {
                Backend::Cuda | Backend::Hip => vec![(0, 12 * GIB), (1, 12 * GIB)],
                Backend::Vulkan => {
                    vulkan.iter().map(|info| (info.ordinal, info.total_memory)).collect()
                }
            })
        };
        let devices = devices_of(loads, used, sizes).map_err(|e| e.to_string())?;
        VramCap::parse(cap).unwrap().check(&devices)
    }

    /// One size without `--devices` is held against the card a load takes, not against the
    /// integrated GPU it leaves out; named, that one counts.
    #[test]
    fn one_cap_is_not_held_against_a_device_a_load_leaves_out() {
        for integrated_first in [false, true] {
            let known = desktop(integrated_first);
            let load = on(Backend::Vulkan, None);
            assert_eq!(check("10G", std::slice::from_ref(&load), &known), Ok(()));
            let said = check("17G", &[load], &known).unwrap_err();
            assert!(said.contains("is more than the 16.00 GiB it has"), "{said}");
            let said = check("10G", &[on(Backend::Vulkan, Some(vec![0, 1]))], &known).unwrap_err();
            assert!(said.contains("is more than the 5.00 GiB it has"), "{said}");
        }
        // A cap on the integrated GPU by its number does nothing there, and says so.
        let said = check("1:4G", &[on(Backend::Vulkan, None)], &desktop(false)).unwrap_err();
        assert!(said.starts_with("device 1 is not one the engine uses"), "{said}");
    }

    /// A cap by device number of a server with one model on CUDA's two cards and one on the first
    /// Vulkan device.
    #[test]
    fn a_cap_by_number_serves_models_on_both_backends() {
        let known = desktop(false);
        let loads = [on(Backend::Cuda, Some(vec![0, 1])), on(Backend::Vulkan, Some(vec![0]))];
        assert_eq!(check("0:10G,1:11G", &loads, &known), Ok(()));
        // The order of the models does not matter, nor a second one on the same devices.
        let turned = [loads[1].clone(), loads[0].clone(), loads[1].clone()];
        assert_eq!(check("0:10G,1:11G", &turned, &known), Ok(()));
        let said = check("0:10G,1:11G", &loads[1..], &known).unwrap_err();
        assert_eq!(said, "device 1 is not one the engine uses (--devices); it uses Vulkan0");
        let said = check("0:13G", &loads, &known).unwrap_err();
        assert!(said.starts_with("13.00 GiB for CUDA0 is more"), "{said}");
    }

    /// A pool's device part is the limit also under a named cap: the cap leaves what the device
    /// holds plus its part of the pool.
    #[test]
    fn the_limit_of_a_pool_is_its_part_also_under_a_cap() {
        let pool = Pool { bytes: 12 * GIB, host: 3 * GIB / 2 };
        assert_eq!(vulkan_limit(Some(14 * GIB), GIB, Some(&pool)), Some(23 * GIB / 2));
        assert_eq!(vulkan_limit(Some(14 * GIB), GIB, None), Some(14 * GIB));
    }
}
