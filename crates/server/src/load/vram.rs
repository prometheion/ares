//! The VRAM the engine leaves on each device: the operator's cap
//! (`--vram`), or a reserve for other programs where the device shows the
//! need, and the line of the log that says what a plan may take there.
//!
//! The cap is the server's, for all loaded models together, and it counts
//! everything the driver counts for the process on the device (NVML on CUDA;
//! on Vulkan the largest count there is, `ares_gpu::own_vram`). It is
//! checked once when the server starts and set on every device a load opens
//! (`ares_cuda::vram`, `ares_gpu::set_vulkan_vram_limit`), before anything is
//! planned there. A CUDA device without a cap gets the reserve its state asks
//! for at that moment (`ares_cuda::vram::reserve`); a Vulkan device keeps none.

use std::sync::Mutex;

use ares_core::units::Bytes;
use ares_cuda::Device;
use ares_cuda::vram::{VramLimit, set_vram_limit};

use crate::plan::{Backend, LoadOptions, VramCap};

/// The cap the server was started with.
static CAP: Mutex<Option<VramCap>> = Mutex::new(None);

/// Sets the server's cap (`None`: none), after checking it against the
/// devices of the backends `loads`, the models the server may load, run on
/// (none named: a load without options). On CUDA a cap needs NVML, which
/// counts what the process holds on a device; on Vulkan there is always a
/// count (`ares_gpu::own_vram`). `Err` says why the cap cannot be.
pub fn set_vram_cap(cap: Option<VramCap>, loads: &[LoadOptions]) -> Result<(), String> {
    if let Some(cap) = &cap {
        let any = [LoadOptions::new("")];
        let loads = if loads.is_empty() { &any } else { loads };
        for (backend, sizes, used) in devices_of(loads).map_err(|e| format!("--vram: {e}"))? {
            if backend == Backend::Cuda {
                ares_cuda::nvml_available().map_err(|e| {
                    format!(
                        "--vram needs NVML (libnvidia-ml.so.1, which comes with the NVIDIA \
                         driver) to count what the engine holds on a device: {e}"
                    )
                })?;
            }
            cap.check(&sizes, used.as_deref()).map_err(|why| format!("--vram: {why}"))?;
        }
    }
    *CAP.lock().unwrap_or_else(|e| e.into_inner()) = cap;
    Ok(())
}

/// The devices of a backend: their numbers and sizes, and those the loads may use (`None`: all).
type Used = (Backend, Vec<(u32, u64)>, Option<Vec<u32>>);

/// The devices of every backend that `loads` run on.
fn devices_of(loads: &[LoadOptions]) -> Result<Vec<Used>, super::LoadError> {
    let mut found: Vec<Used> = Vec::new();
    for load in loads {
        let (backend, _) = super::devices::backend_of(load)?;
        let used = match (&load.devices, backend) {
            (None, _) => None,
            (Some(devices), Backend::Cuda) => Some(devices.clone()),
            // By the loader's numbers, whatever `--devices` named them by.
            (Some(_), Backend::Vulkan) => {
                let used = super::devices::usable_vulkan(load)?;
                Some(used.iter().map(|info| info.ordinal).collect())
            }
        };
        match found.iter_mut().find(|(known, _, _)| *known == backend) {
            Some((_, _, all)) => {
                *all = all.take().zip(used).map(|(all, more)| [all, more].concat());
            }
            None => found.push((backend, sizes_of(backend)?, used)),
        }
    }
    Ok(found)
}

/// The number and the size of every device of `backend`: what a device has, the driver's own
/// reserve included where NVML says it, which is the size the card is sold with and what an
/// operator names.
fn sizes_of(backend: Backend) -> Result<Vec<(u32, u64)>, super::LoadError> {
    let whole = |pci: Option<ares_cuda::PciAddress>, reported: u64| {
        let seen = pci.and_then(|pci| ares_cuda::device_use(pci).ok());
        seen.map_or(reported, |seen| seen.total.max(reported))
    };
    Ok(match backend {
        Backend::Cuda => ares_cuda::devices()?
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
fn cap_of(ordinal: u32) -> Option<u64> {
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

/// What a plan may take of each CUDA device a load with `options` would use, read now by NVML
/// without opening a device ([`room_before`]): ordinals and bytes. `None` where it cannot be read:
/// a load on Vulkan, or no NVML. A failed load with a drafter is set against what its devices held
/// before it (`drafters::Blame`, #302).
pub(crate) fn rooms(options: &crate::plan::LoadOptions) -> Option<Vec<(u32, u64)>> {
    let (backend, _) = super::devices::backend_of(options).ok()?;
    if backend != crate::plan::Backend::Cuda {
        return None;
    }
    ares_cuda::nvml_available().ok()?;
    let used = super::devices::usable_cuda(options).ok()?;
    Some(used.iter().map(|info| (info.ordinal, room_before(info))).collect())
}

/// What a plan may take of a Vulkan device of `total` bytes that is not open, when nothing else
/// is on it: all of it, or what the cap leaves.
pub(crate) fn vulkan_room_before(ordinal: u32, total: u64) -> u64 {
    cap_of(ordinal).map_or(total, |cap| total.min(cap))
}

/// Sets what the engine leaves on the Vulkan device `device` (its cap, if it has one), and
/// returns the words of the log for it: whose count the cap goes by, and what that covers.
pub(crate) fn limit_vulkan(device: &ares_vulkan::Device) -> String {
    let cap = cap_of(device.ordinal());
    ares_gpu::set_vulkan_vram_limit(device.ordinal(), cap.map(VramLimit::Cap));
    match cap {
        Some(cap) => {
            let own = ares_gpu::own_vram(device);
            format!(
                "a cap of {} (--vram), of which the engine holds {} there already ({})",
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
