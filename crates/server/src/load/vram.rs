//! The VRAM the engine leaves on each device: the operator's cap
//! (`--vram`), or a reserve for other programs where the device shows the
//! need, and the line of the log that says what a plan may take there.
//!
//! The cap is the server's, for all loaded models together, and it counts
//! everything the driver counts for the process on the device (NVML, or Linux's
//! amdgpu driver on an AMD card). It is
//! checked once when the server starts and set on every device a load opens
//! (`ares_cuda::vram`), before anything is planned there. A device without a
//! cap gets the reserve its state asks for at that moment
//! (`ares_cuda::vram::reserve`).

use std::sync::Mutex;

use ares_core::units::Bytes;
use ares_cuda::vram::{VramLimit, set_vram_limit};
use ares_cuda::{Device, Vendor};

use crate::plan::{LoadOptions, VramCap};

/// The cap the server was started with.
static CAP: Mutex<Option<VramCap>> = Mutex::new(None);

/// Sets the server's cap (`None`: none), after checking it against the
/// devices the driver reports and `used`, the devices the models may use
/// (`None`: all). `vendor` says whose devices they are, and is asked only for a cap: for a server
/// [`super::vendor_of`] its models' options, for a self-check the vendor it drives
/// (`selfcheck::Options::vendor`). A cap needs a count of what the process holds
/// on a device: NVML's, or the amdgpu driver's. `Err` says why the cap cannot be.
pub fn set_vram_cap(
    cap: Option<VramCap>,
    used: Option<&[u32]>,
    vendor: impl FnOnce() -> Vendor,
) -> Result<(), String> {
    if let Some(cap) = &cap {
        let vendor = vendor();
        ares_cuda::use_is_counted(vendor).map_err(|e| {
            let counter = match vendor {
                Vendor::Nvidia => "NVML (libnvidia-ml.so.1, which comes with the NVIDIA driver)",
                Vendor::Amd => "Linux's amdgpu driver",
            };
            format!("--vram needs {counter} to count what the engine holds on a device: {e}")
        })?;
        let devices = ares_cuda::devices_of(vendor).map_err(|e| format!("--vram: {e}"))?;
        // What a device has, the driver's own reserve included: the size the
        // card is sold with, which is what an operator names.
        let sizes: Vec<(u32, u64)> = devices
            .iter()
            .map(|info| {
                let total = ares_cuda::device_use(info.pci).map_or(info.total_memory, |u| u.total);
                (info.ordinal, total)
            })
            .collect();
        cap.check(&sizes, used).map_err(|why| format!("--vram: {why}"))?;
    }
    *CAP.lock().unwrap_or_else(|e| e.into_inner()) = cap;
    Ok(())
}

/// Whether the server was started with a cap (`--vram`).
pub(crate) fn capped() -> bool {
    CAP.lock().unwrap_or_else(|e| e.into_inner()).is_some()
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
