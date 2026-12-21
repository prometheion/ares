//! A timeline semaphore that several devices share: the one thing Vulkan has
//! that orders work between logical devices on the devices themselves.
//!
//! The semaphore is made on the first device, exported as a file descriptor
//! (`VK_KHR_external_semaphore_fd`, `OPAQUE_FD`) and imported by the others;
//! afterwards every device has its own handle of one counter. A batch of one
//! device sets the counter to a value when it has finished, and a batch of
//! another waits until the counter has reached it. The host is not involved
//! once the batches are submitted.

use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

use ash::vk;

use crate::device::Device;
use crate::error::{Check, CheckLost, Error, Result};
use crate::stream::Stream;

struct Handle {
    device: Device,
    semaphore: vk::Semaphore,
}

/// A timeline counter that streams of several devices set and wait for.
///
/// Values only grow. A value is set by [`SharedTimeline::signal`] after the
/// work enqueued before it, and [`SharedTimeline::wait`] makes the work
/// enqueued after it wait for the value; which values are used for what is
/// up to the caller (the [`Mesh`](crate::Mesh) numbers its exchanges).
pub struct SharedTimeline {
    handles: Vec<Handle>,
}

impl std::fmt::Debug for SharedTimeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedTimeline")
            .field("devices", &self.handles.iter().map(|h| h.device.ordinal()).collect::<Vec<_>>())
            .finish()
    }
}

impl SharedTimeline {
    /// A counter at 0 shared by `devices`. Fails when a device cannot export
    /// or import timeline semaphores, or when the devices are not of one
    /// driver.
    pub fn new(devices: &[Device]) -> Result<Self> {
        let Some(first) = devices.first() else {
            return Err(Error::invalid("shared timeline", "no devices"));
        };
        for device in devices {
            let sharing = &device.physical().sharing;
            if !sharing.timeline_fd || device.0.semaphore_fd.is_none() {
                return Err(Error::Unsupported {
                    device: device.info().name.clone(),
                    reason: "it cannot share timeline semaphores (VK_KHR_external_semaphore_fd)"
                        .into(),
                });
            }
            if sharing.driver_uuid != first.physical().sharing.driver_uuid {
                return Err(Error::Unsupported {
                    device: device.info().name.clone(),
                    reason: "it is not of the same driver as the first device".into(),
                });
            }
        }
        let mut timeline = Self { handles: Vec::new() };
        // The exporting handle.
        let semaphore = create(first, true)?;
        timeline.handles.push(Handle { device: first.clone(), semaphore });
        for device in &devices[1..] {
            let fd = export(first, semaphore)?;
            let imported = create(device, false)?;
            // Pushed before the import, so that the handle is destroyed if it fails.
            timeline.handles.push(Handle { device: device.clone(), semaphore: imported });
            import(device, imported, fd)?;
        }
        Ok(timeline)
    }

    fn handle(&self, device: &Device) -> Result<&Handle> {
        self.handles.iter().find(|h| h.device.same_device(device)).ok_or_else(|| {
            Error::invalid(
                "shared timeline",
                "the stream is on a device the timeline is not shared with",
            )
        })
    }

    /// Enqueues on `stream`: the counter is set to `value` once everything
    /// enqueued on the stream before this call has finished. The stream's
    /// batch is submitted at once, so that a device that waits for the value
    /// can rely on the work being on its way.
    ///
    /// `value` must be greater than every value set before.
    pub fn signal(&self, stream: &Stream, value: u64) -> Result<()> {
        stream.signal_shared(self.handle(stream.device())?.semaphore, value)
    }

    /// Enqueues on `stream`: work enqueued after this call starts only when
    /// the counter has reached `value`.
    pub fn wait(&self, stream: &Stream, value: u64) -> Result<()> {
        stream.wait_shared(self.handle(stream.device())?.semaphore, value)
    }

    /// The counter as `device` sees it right now.
    pub fn value(&self, device: &Device) -> Result<u64> {
        device.timeline_value(self.handle(device)?.semaphore)
    }
}

impl Drop for SharedTimeline {
    fn drop(&mut self) {
        // Streams may hold waits and signals on the semaphores, recorded or
        // submitted. Every device submits what it has before any of them
        // waits (a device may wait for a value another one has yet to set).
        for handle in &self.handles {
            handle.device.flush_streams();
        }
        for handle in &self.handles {
            let _ = handle.device.synchronize();
        }
        for handle in &self.handles {
            // SAFETY: nothing on the device uses the semaphore any more; each
            // handle is destroyed once.
            unsafe { handle.device.raw().destroy_semaphore(handle.semaphore, None) };
        }
    }
}

fn create(device: &Device, exportable: bool) -> Result<vk::Semaphore> {
    let mut kind = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let mut export_info = vk::ExportSemaphoreCreateInfo::default()
        .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    let mut info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
    if exportable {
        info = info.push_next(&mut export_info);
    }
    // SAFETY: the timelineSemaphore feature is enabled on the device and
    // `info` describes a timeline semaphore.
    unsafe { device.raw().create_semaphore(&info, None) }.check("vkCreateSemaphore")
}

fn export(device: &Device, semaphore: vk::Semaphore) -> Result<OwnedFd> {
    let loader = device.0.semaphore_fd.as_ref().expect("checked by new");
    let info = vk::SemaphoreGetFdInfoKHR::default()
        .semaphore(semaphore)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    // SAFETY: the semaphore was created exportable as this handle type.
    let fd = unsafe { loader.get_semaphore_fd(&info) }.check("vkGetSemaphoreFdKHR")?;
    // SAFETY: a new descriptor that nothing else owns.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn import(device: &Device, semaphore: vk::Semaphore, fd: OwnedFd) -> Result<()> {
    let loader = device.0.semaphore_fd.as_ref().expect("checked by new");
    let info = vk::ImportSemaphoreFdInfoKHR::default()
        .semaphore(semaphore)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
        .fd(fd.as_raw_fd());
    // SAFETY: the semaphore is a timeline semaphore of this device that no
    // batch uses yet; the descriptor is an exported semaphore.
    unsafe { loader.import_semaphore_fd(&info) }.check("vkImportSemaphoreFdKHR")?;
    // The driver owns the descriptor now.
    let _ = fd.into_raw_fd();
    Ok(())
}

/// A timeline counter of one device that the host sets (`vkSignalSemaphore`) and a stream's work
/// waits for: work enqueued after [`HostGate::wait`] starts only once the host has opened the
/// gate to that value. This is how a step can hand the decode kernels of the experts a route
/// record whose missing experts the host has seen to, with no kernel waiting on the device
/// (#214, `docs/dev/architecture/vulkan.md`, "The mixture models' kernels"): the batch of the
/// experts is submitted ahead and waits in the queue, not in a kernel, so no driver timeout runs
/// while it waits. One queue runs its batches in order, so whatever the host needs the device
/// to do before the gate opens (an upload into a slot) cannot be a later batch of that queue:
/// the host writes it itself, into memory the device reads (unified memory, or memory the host
/// maps), or the step is split there instead. For the same reason nothing that uses the queue
/// and waits for it (a synchronous read or write of a buffer, a synchronisation of the device)
/// may run while a gate the host has yet to open holds it: it would wait for good.
pub struct HostGate {
    device: Device,
    semaphore: vk::Semaphore,
    /// The highest value work was made to wait for.
    awaited: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for HostGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostGate").field("device", &self.device.ordinal()).finish()
    }
}

impl HostGate {
    /// A gate at 0 on `device`.
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            semaphore: create(device, false)?,
            awaited: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Enqueues on `stream` (of the gate's device): work enqueued after this call starts only
    /// when the gate is open to `value`. The batch recorded so far is submitted first.
    pub fn wait(&self, stream: &Stream, value: u64) -> Result<()> {
        if !stream.device().same_device(&self.device) {
            return Err(Error::invalid("host gate", "the stream is on another device"));
        }
        self.awaited.fetch_max(value, std::sync::atomic::Ordering::Relaxed);
        stream.wait_shared(self.semaphore, value)
    }

    /// Opens the gate to `value` from the host: the work that waits for it, or for less, may
    /// start. `value` must be greater than every value it was opened to before.
    pub fn open(&self, value: u64) -> Result<()> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(value);
        // SAFETY: a timeline semaphore of this device; the value only grows (the caller's).
        unsafe { self.device.raw().signal_semaphore(&info) }.check("vkSignalSemaphore")
    }

    /// The value the gate is open to.
    pub fn value(&self) -> Result<u64> {
        // SAFETY: a timeline semaphore of this device.
        unsafe { self.device.raw().get_semaphore_counter_value(self.semaphore) }
            .check_lost(&self.device, "vkGetSemaphoreCounterValue")
    }
}

impl Drop for HostGate {
    fn drop(&mut self) {
        // Work that still waits for the gate would wait for good: open it to the highest value
        // waited for, then let the device finish before the semaphore goes.
        let awaited = *self.awaited.get_mut();
        if self.value().is_ok_and(|value| value < awaited) {
            let _ = self.open(awaited);
        }
        self.device.flush_streams();
        let _ = self.device.synchronize();
        // SAFETY: nothing on the device uses the semaphore any more.
        unsafe { self.device.raw().destroy_semaphore(self.semaphore, None) };
    }
}

/// How a step on a device hands the decode kernels of the experts a route record whose missing
/// experts the host has seen to (#214). Vulkan has no kernel that waits for the host (a device
/// has one queue, and this machine's NVIDIA driver never shows a polling kernel the CPU's write),
/// so the device must not reach a layer's experts before the host is done with its record:
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handoff {
    /// The step is split at the layer: the host waits for the router's record, enqueues what
    /// the misses need (an upload into a slot is a copy of this queue) and then the experts.
    /// Every device can; the device idles while the host reacts.
    Split,
    /// The whole step is enqueued ahead and the experts of a layer wait behind a [`HostGate`]
    /// the host opens once it has written what the misses need itself, into memory the device
    /// reads: a device whose memory is the system's.
    Gate,
}

impl Handoff {
    /// The handoff of a device: [`Handoff::Gate`] on unified memory, where the host writes a
    /// missing expert where the device reads it and the gate cost a layer less than the split
    /// (the Arc iGPU of Arrow Lake, the host writing 1 KiB a layer into imported host memory as
    /// the split uploads it: 207 to 211 us more than the same work with no host in it, against
    /// 306 to 327 for the split), else [`Handoff::Split`]: on a discrete card an upload is a
    /// copy of the one queue, which cannot run behind a closed gate, and the gate saves 0 to 6
    /// us a layer there (RTX 4070 17 to 18 against 20, RTX 3060 27 to 30 against 33, RTX 5060
    /// Ti 24 to 27 against 23 to 27; `examples/vk_handoff_bench.rs`,
    /// `docs/dev/experiments/vulkan-mixture-kernels.md`). Measured on these classes only
    /// ([`Handoff::measured_on`]).
    pub fn of(unified_memory: bool) -> Self {
        if unified_memory { Self::Gate } else { Self::Split }
    }

    /// Whether the rule of [`Handoff::of`] was measured on devices of this class (PCI vendor
    /// `vendor_id`, unified memory or not): Intel's integrated GPUs (the Arc iGPU of Arrow
    /// Lake) and NVIDIA's discrete cards (RTX 4070, 3060, 5060 Ti). Every other class takes the
    /// rule of its memory unmeasured: AMD's discrete cards and APUs, NVIDIA's and other
    /// vendors' integrated GPUs, Intel's discrete cards. Where the host's write into memory the
    /// device reads is slower than a copy of the queue (an APU whose pool lies in a carve-out,
    /// uncached host writes), the gate can lose there; `examples/vk_handoff_bench.rs` decides.
    pub fn measured_on(vendor_id: u32, unified_memory: bool) -> bool {
        matches!((vendor_id, unified_memory), (0x8086, true) | (0x10de, false))
    }

    /// The handoff of a device and why, for the log at load. The mixture does not build the
    /// gate yet and splits on unified memory too (`Part::splits_at_experts` in `ares-model`),
    /// so the note of a [`Handoff::Gate`] device names the split it gets and the gate its
    /// memory takes once built.
    pub fn note(vendor_id: u32, unified_memory: bool) -> String {
        let handoff = Self::of(unified_memory);
        let (how, memory) = match handoff {
            Self::Gate => (
                "a split at the layer until the host gate its unified memory takes is built",
                "unified memory",
            ),
            Self::Split => ("a split at the layer, by its memory of its own", "memory of its own"),
        };
        let measured = if Self::measured_on(vendor_id, unified_memory) {
            "measured on devices of its class".to_owned()
        } else {
            format!(
                "not measured on devices of its class (vendor {vendor_id:#06x}, {memory}): \
                 vk_handoff_bench decides (#214)"
            )
        };
        format!("the experts' misses are handed over by {how}; {measured}")
    }
}

#[cfg(test)]
mod tests {
    use super::Handoff;

    /// The gate on unified memory, where the host writes a miss where the device reads it; the
    /// split on a discrete card, where an upload is a copy of the one queue (#214).
    #[test]
    fn the_handoff_follows_the_memory_of_the_device() {
        assert_eq!(Handoff::of(true), Handoff::Gate);
        assert_eq!(Handoff::of(false), Handoff::Split);
    }

    /// Review 1 of #214: the classes the rule was not measured on are named, and the log at
    /// load says so for them.
    #[test]
    fn the_log_names_a_class_the_rule_was_not_measured_on() {
        let (intel, nvidia, amd) = (0x8086, 0x10de, 0x1002);
        assert!(Handoff::measured_on(intel, true) && Handoff::measured_on(nvidia, false));
        for (vendor, unified) in [(amd, true), (amd, false), (intel, false), (nvidia, true)] {
            assert!(!Handoff::measured_on(vendor, unified), "{vendor:#x} {unified}");
        }
        assert_eq!(
            Handoff::note(amd, true),
            "the experts' misses are handed over by a split at the layer until the host gate \
             its unified memory takes is built; not measured on devices of its class (vendor \
             0x1002, unified memory): vk_handoff_bench decides (#214)"
        );
        assert!(Handoff::note(nvidia, false).ends_with("; measured on devices of its class"));
    }

    /// Review of chunk F2: the mixture splits on unified memory too until the gate is built,
    /// so the log at load names the split there, as the server's tests read it.
    #[test]
    fn the_log_names_the_split_the_mixture_does_on_unified_memory() {
        for (vendor, unified) in [(0x8086, true), (0x1002, true), (0x10de, false)] {
            let note = Handoff::note(vendor, unified);
            assert!(note.contains("handed over by a split at the layer"), "{note}");
        }
    }
}
