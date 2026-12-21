//! Page-locked host memory of either backend, for the code that books it apart from a step:
//! the engine's RAM limit and what it locks (`ares_runtime::PinnedRam`), the tables a model
//! reads on the host. Nothing here is on the hot path of a step, so a device is one enum of
//! the two backends ([`HostDevice`]) and not a type parameter, which keeps the books and their
//! many users free of one.
//!
//! What a step copies from and to stays the backend's own ([`crate::PinnedBuffer`]); memory
//! locked here is copied by the backend that locked it, as the devices of an engine are all of
//! one backend.

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{DevicePtr, Result};

/// A device that host memory is locked for.
#[derive(Clone, Debug)]
pub enum HostDevice {
    Cuda(ares_cuda::Device),
    Vulkan(ares_vulkan::Device),
}

impl From<&ares_cuda::Device> for HostDevice {
    fn from(device: &ares_cuda::Device) -> Self {
        HostDevice::Cuda(device.clone())
    }
}

impl From<&ares_vulkan::Device> for HostDevice {
    fn from(device: &ares_vulkan::Device) -> Self {
        HostDevice::Vulkan(device.clone())
    }
}

impl From<&HostDevice> for HostDevice {
    fn from(device: &HostDevice) -> Self {
        device.clone()
    }
}

impl HostDevice {
    /// The device's name, as its driver reports it.
    pub fn name(&self) -> &str {
        match self {
            HostDevice::Cuda(device) => &device.info().name,
            HostDevice::Vulkan(device) => &device.info().name,
        }
    }

    /// Whether the device takes host pages where they lie ([`HostDevice::register`],
    /// [`HostDevice::mapped`]): CUDA's always, a Vulkan device's by its driver (AMD's drivers
    /// re-fault every page of imported memory at each submission and take only memory they
    /// allocate themselves, [`HostDevice::allocated`], #438).
    pub fn imports_host_pages(&self) -> bool {
        match self {
            HostDevice::Cuda(_) => true,
            HostDevice::Vulkan(device) => device.imports_host_pages(),
        }
    }

    /// `len` bytes of memory that the driver allocated for the host and only this device copies
    /// from and to, and where the device's kernels read and write it: for a device that takes no
    /// host pages ([`HostDevice::imports_host_pages`]). The memory is in a type the CPU caches
    /// (it reads and writes it at the speed of RAM) and is zeroed when `zeroed`; otherwise its
    /// pages are untouched, and the caller writes a byte before anything reads it. A CUDA device
    /// refuses it by name: it locks the host's own memory.
    pub fn allocated(&self, len: usize, zeroed: bool) -> Result<(HostPinned, DevicePtr)> {
        match self {
            HostDevice::Cuda(_) => Err(crate::Error::from(ares_cuda::Error::Invalid {
                what: "host allocation",
                detail: "CUDA locks the host's own pages in place and allocates none".into(),
            })),
            HostDevice::Vulkan(device) => {
                let fill =
                    if zeroed { ares_vulkan::HostFill::Zero } else { ares_vulkan::HostFill::Any };
                let buffer = ares_vulkan::PinnedBuffer::allocated(device, len, fill)?;
                let at = buffer.device_ptr(device)?;
                Ok((HostPinned::Vulkan(buffer), crate::vulkan::ptr(at)))
            }
        }
    }

    /// `len` bytes of page-locked memory that every device of the backend copies from and to
    /// (`ares_cuda::PinnedBuffer::new`, `ares_vulkan::PinnedBuffer::shared`): a few bytes per
    /// step, as on Vulkan each device imports them (an import costs RADV's every submission the
    /// more the larger it is, #438).
    pub fn shared_pinned(&self, len: usize) -> Result<HostPinned> {
        Ok(match self {
            HostDevice::Cuda(device) => {
                HostPinned::Cuda(ares_cuda::PinnedBuffer::new(device, len)?)
            }
            HostDevice::Vulkan(device) => {
                HostPinned::Vulkan(ares_vulkan::PinnedBuffer::shared(device, len)?)
            }
        })
    }

    /// `len` bytes of page-locked memory that only this device copies from and to: on Vulkan
    /// the device's own memory that the host maps, which costs its submissions nothing
    /// (`ares_vulkan::PinnedBuffer::for_device`: an import of host pages costs RADV's every
    /// submission, #182); on CUDA [`HostDevice::shared_pinned`].
    pub fn pinned_for_device(&self, len: usize) -> Result<HostPinned> {
        Ok(match self {
            HostDevice::Cuda(device) => {
                HostPinned::Cuda(ares_cuda::PinnedBuffer::new(device, len)?)
            }
            HostDevice::Vulkan(device) => {
                HostPinned::Vulkan(ares_vulkan::PinnedBuffer::for_device(device, len)?)
            }
        })
    }

    /// Locks `len` bytes at `ptr` in place for the devices (`HostRegistration::new` of the
    /// backend; Vulkan refuses `read_only` by name).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::HostRegistration::new`: the range stays mapped until the lock is
    /// dropped, page-aligned, a whole number of pages.
    pub unsafe fn register(&self, ptr: *const u8, len: usize, read_only: bool) -> Result<HostLock> {
        Ok(match self {
            HostDevice::Cuda(device) => {
                // SAFETY: the caller's guarantee is the one of the call it forwards to.
                let lock =
                    unsafe { ares_cuda::HostRegistration::new(device, ptr, len, read_only)? };
                HostLock::Cuda(lock)
            }
            HostDevice::Vulkan(device) => {
                // SAFETY: as above.
                let lock =
                    unsafe { ares_vulkan::HostRegistration::new(device, ptr, len, read_only)? };
                HostLock::Vulkan(lock)
            }
        })
    }

    /// The table of a far pool of K and V beyond VRAM on this device ([`FarTable`]): layers whose
    /// slots take `entries[l]` bytes, cut into `pieces` pieces of `piece_slots` slots, layer `l`
    /// at `starts[l]` for the host (one range per layer, of which pieces are locked). On Vulkan
    /// no piece is locked yet: each is [`FarTable::set`] where its lock puts it, and
    /// [`FarTable::publish`]ed, before a kernel reads it.
    pub fn far_table(
        &self,
        starts: &[DevicePtr],
        entries: &[u64],
        pieces: u32,
        piece_slots: u32,
    ) -> Result<FarTable> {
        if starts.len() != entries.len() || entries.is_empty() || pieces == 0 || piece_slots == 0 {
            return Err(crate::Error::from(ares_cuda::Error::Invalid {
                what: "far pool",
                detail: format!(
                    "{} starts and {} entry sizes of {pieces} pieces of {piece_slots} slots",
                    starts.len(),
                    entries.len()
                ),
            }));
        }
        let addresses = match self {
            HostDevice::Cuda(_) => Addresses::Cuda(starts.to_vec()),
            HostDevice::Vulkan(device) => {
                let table =
                    ares_vulkan::FarTable::new(device, entries.len() as u32, pieces, piece_slots)?;
                let places = entries
                    .iter()
                    .map(|_| (0..pieces).map(|_| AtomicU64::new(0)).collect())
                    .collect();
                Addresses::Vulkan { table, places }
            }
        };
        Ok(FarTable { piece_slots, entries: entries.to_vec(), addresses })
    }

    /// Locks `len` bytes at `ptr` and gives their address for this device's kernels, which
    /// read and write the memory over the bus (`HostRegistration::mapped` of the backend).
    ///
    /// # Safety
    ///
    /// As for [`HostDevice::register`].
    pub unsafe fn mapped(&self, ptr: *mut u8, len: usize) -> Result<(HostLock, DevicePtr)> {
        Ok(match self {
            HostDevice::Cuda(device) => {
                // SAFETY: the caller's guarantee is the one of the call it forwards to.
                let (lock, at) = unsafe { ares_cuda::HostRegistration::mapped(device, ptr, len)? };
                (HostLock::Cuda(lock), at)
            }
            HostDevice::Vulkan(device) => {
                // SAFETY: as above.
                let (lock, at) =
                    unsafe { ares_vulkan::HostRegistration::mapped(device, ptr, len)? };
                (HostLock::Vulkan(lock), crate::vulkan::ptr(at))
            }
        })
    }
}

/// The bytes of memory the drivers of this process allocated for the host that the kernel does
/// not count in the process's resident set (AMD's Vulkan drivers' memory, #438): what the
/// engine's view of the machine's memory adds to the process's resident memory to know what it
/// holds itself. 0 on CUDA and wherever a driver's host memory is in the process's pages.
pub fn driver_host_bytes_outside_rss() -> u64 {
    ares_vulkan::host_bytes_outside_rss()
}

/// Page-locked memory of either backend, freed when dropped.
#[derive(Debug)]
pub enum HostPinned {
    Cuda(ares_cuda::PinnedBuffer),
    Vulkan(ares_vulkan::PinnedBuffer),
}

impl HostPinned {
    pub fn as_ptr(&self) -> *const u8 {
        match self {
            HostPinned::Cuda(buffer) => buffer.as_ptr(),
            HostPinned::Vulkan(buffer) => buffer.as_ptr(),
        }
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            HostPinned::Cuda(buffer) => buffer.as_mut_ptr(),
            HostPinned::Vulkan(buffer) => buffer.as_mut_ptr(),
        }
    }
}

impl Deref for HostPinned {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            HostPinned::Cuda(buffer) => buffer,
            HostPinned::Vulkan(buffer) => buffer,
        }
    }
}

impl DerefMut for HostPinned {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            HostPinned::Cuda(buffer) => buffer,
            HostPinned::Vulkan(buffer) => buffer,
        }
    }
}

/// Host memory locked in place for the devices of either backend, unlocked when dropped.
#[derive(Debug)]
pub enum HostLock {
    Cuda(ares_cuda::HostRegistration),
    Vulkan(ares_vulkan::HostRegistration),
}

/// How the kernels of a device find the slots of a far pool of K and V beyond VRAM, and where its
/// slots lie for the device's copies (`ares_model`'s `blocks/far.rs`): host memory of one range
/// per layer, locked in pieces of [`FarTable::piece_slots`] slots as the sequences reach far
/// pages and given back when no page in use lies in a piece.
///
/// A CUDA device reads registered memory at its host address, so a layer's slots are one range
/// of addresses there and the kernels take its start. A Vulkan device reads each locked piece,
/// an import of its own, at an address of its own: the kernels take the address of the layer's
/// table of pieces (`ares_vulkan::FarTable`), which [`FarTable::set`] and
/// [`FarTable::publish`] keep current as pieces are locked and given back.
#[derive(Debug)]
pub struct FarTable {
    piece_slots: u32,
    entries: Vec<u64>,
    addresses: Addresses,
}

#[derive(Debug)]
enum Addresses {
    /// Where each layer's slots start.
    Cuda(Vec<DevicePtr>),
    /// The table the kernels read, and where each layer's pieces lie (0: not locked).
    Vulkan { table: ares_vulkan::FarTable, places: Vec<Vec<AtomicU64>> },
}

impl FarTable {
    /// The slots of a piece.
    pub fn piece_slots(&self) -> u32 {
        self.piece_slots
    }

    /// The layers of the pool.
    pub fn layers(&self) -> usize {
        self.entries.len()
    }

    /// What the attention kernels take as the far pool of layer `layer` (their `far_pool`).
    pub fn kernels(&self, layer: usize) -> Result<DevicePtr> {
        match &self.addresses {
            Addresses::Cuda(starts) => Ok(starts[layer]),
            Addresses::Vulkan { table, .. } => Ok(crate::vulkan::ptr(table.layer(layer as u32)?)),
        }
    }

    /// Where far slot `slot` of layer `layer` lies for the device's copies, while its piece is
    /// locked (on Vulkan a slot of a piece that is not locked is at no buffer's address, and a
    /// copy of it fails).
    pub fn slot(&self, layer: usize, slot: u32) -> DevicePtr {
        let entry = self.entries[layer];
        match &self.addresses {
            Addresses::Cuda(starts) => starts[layer].offset(u64::from(slot) * entry),
            Addresses::Vulkan { places, .. } => {
                let (piece, rest) = (slot / self.piece_slots, slot % self.piece_slots);
                let at = places[layer][piece as usize].load(Ordering::Acquire);
                DevicePtr::NULL.offset(at).offset(u64::from(rest) * entry)
            }
        }
    }

    /// Piece `piece` of layer `layer` is locked at `at` for the device (`None`: given back).
    /// On CUDA the pieces lie where the layer's range puts them, and nothing changes.
    pub fn set(&self, layer: usize, piece: u32, at: Option<DevicePtr>) -> Result<()> {
        if let Addresses::Vulkan { table, places } = &self.addresses {
            let raw = at.map_or(0, DevicePtr::as_raw);
            table.set(layer as u32, piece, at.map(crate::vulkan::vk))?;
            places[layer][piece as usize].store(raw, Ordering::Release);
        }
        Ok(())
    }

    /// Makes what [`FarTable::set`] changed visible to the steps enqueued from now on (Vulkan
    /// writes the device's table and waits for it), between steps.
    pub fn publish(&self) -> Result<()> {
        if let Addresses::Vulkan { table, .. } = &self.addresses {
            table.publish()?;
        }
        Ok(())
    }
}
