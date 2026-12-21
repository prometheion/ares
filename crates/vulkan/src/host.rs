//! Host memory that the devices copy from and to on their streams: the counterpart of
//! CUDA's page-locked memory (`PinnedBuffer`, `HostRegistration`), with the same calls.
//!
//! Vulkan's copy commands name buffers, not host addresses, so host memory reaches a device
//! as an import (`VK_EXT_external_memory_host`): a buffer of the device over the same
//! physical pages. CUDA's page-locked memory is portable (every device of the process copies
//! from it), and so is this: a range is imported into every device that is open when it is
//! locked ([`Device::open_devices`]), and a process-wide table maps a host address to its
//! address on each device. [`Stream::copy_from_host`](crate::Stream::copy_from_host) and
//! [`Stream::copy_to_host`](crate::Stream::copy_to_host) look the address up there and record
//! a copy between two buffers of the device, so they take any pointer into such memory, as
//! CUDA's do. A pointer outside it, or into memory locked before the stream's device was
//! opened, is refused with the reason; CUDA would copy ordinary memory through a buffer of
//! the driver and wait for it.
//!
//! The imports are made and dropped where the caller locks and unlocks the memory, which the
//! engine does between steps (`ares-cuda`'s gate has the rule); dropping a buffer of this
//! crate waits for its device, as `cuMemFreeHost` does.
//!
//! An import of host pages costs every submission on RADV, more the more bytes are imported
//! ([`DeviceBuffer::host`] has the reason, #182). So a [`PinnedBuffer`] that only one device
//! can use, because it is the only device open or it is asked for one device
//! ([`PinnedBuffer::for_device`]), is memory the driver allocates and the host maps, entered in
//! the same table; a [`HostRegistration`] of the caller's memory, and a pinned buffer for
//! several devices, are imports.
//!
//! On AMD's drivers that cost is the rule, not a case (#438): such a device takes no host pages
//! of the caller's at all ([`Device::host_rule`]). A [`HostRegistration`] for it is refused by
//! name, and the callers that would have locked their own pages take
//! [`PinnedBuffer::allocated`] instead: memory the driver allocates, cached for the CPU, which
//! the caller uses at the address the driver mapped it at. So is every [`PinnedBuffer::new`] for
//! it, whatever the other devices do. Only a [`PinnedBuffer::shared`] (a step's record, small,
//! read by every device thread) is still an import into each device that can import at all
//! ([`Device::can_import_host`]), so that every device reaches it.

use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::Device;
use crate::device::lock;
use crate::error::{Error, Result};
use crate::memory::{DeviceBuffer, DevicePtr, HostFill, HostPages};

/// One locked range and its address on each device it was imported into.
struct Range {
    start: usize,
    len: usize,
    /// (device, address of `start` on it).
    at: Vec<(usize, DevicePtr)>,
}

/// Every locked range of the process.
static RANGES: Mutex<Vec<Range>> = Mutex::new(Vec::new());

/// A key of a device in [`RANGES`]: the address of its shared state.
fn key(device: &Device) -> usize {
    Arc::as_ptr(&device.0) as usize
}

/// The buffers of one range on the devices that use it (imports, or the driver's memory of one
/// device), in [`RANGES`] while they live.
struct Imports {
    start: usize,
    /// Dropped after the range left the table (fields drop after `Drop::drop`).
    _buffers: Vec<DeviceBuffer>,
}

impl Imports {
    /// Enters `len` bytes at `start`, which `buffers` cover on their devices, in the table.
    fn enter(start: usize, len: usize, buffers: Vec<DeviceBuffer>) -> Result<Self> {
        let at = buffers.iter().map(|b| (key(b.device()), b.ptr())).collect();
        let mut ranges = lock(&RANGES);
        if ranges.iter().any(|r| r.start < start + len && start < r.start + r.len) {
            return Err(Error::invalid(
                "page-locked memory",
                format!("{len} bytes at {start:#x} overlap memory that is locked already"),
            ));
        }
        ranges.push(Range { start, len, at });
        Ok(Self { start, _buffers: buffers })
    }

    /// Imports `len` bytes at `ptr` (the memory of `pages`, or the caller's) into every open
    /// device that `takes` and enters them in the table: [`Device::imports_host_pages`] for the
    /// caller's own pages (a device that takes none ([`Device::host_rule`]) is left out, and
    /// reaches the range only where the caller made it the driver's memory for it,
    /// [`PinnedBuffer::allocated`]), [`Device::can_import_host`] for a buffer that several
    /// devices share.
    ///
    /// # Safety
    ///
    /// The range must stay mapped while the value lives and be aligned for imports.
    unsafe fn new(
        ptr: *mut u8,
        len: usize,
        pages: Option<&Arc<HostPages>>,
        takes: fn(&Device) -> bool,
    ) -> Result<Self> {
        let devices: Vec<Device> = Device::open_devices().into_iter().filter(takes).collect();
        if devices.is_empty() {
            return Err(Error::invalid("page-locked memory", "no device is open"));
        }
        let mut buffers = Vec::with_capacity(devices.len());
        for device in &devices {
            buffers.push(match pages {
                Some(pages) => DeviceBuffer::import_host(device, pages)?,
                // SAFETY: the caller's guarantee.
                None => unsafe { DeviceBuffer::import_host_range(device, ptr, len)? },
            });
        }
        Self::enter(ptr as usize, len, buffers)
    }
}

impl Drop for Imports {
    fn drop(&mut self) {
        lock(&RANGES).retain(|r| r.start != self.start);
    }
}

/// The address on `device` of the `len` bytes of locked host memory at `ptr`.
pub(crate) fn address(device: &Device, ptr: usize, len: usize) -> Result<DevicePtr> {
    let ranges = lock(&RANGES);
    let range = ranges
        .iter()
        .find(|r| r.start <= ptr && ptr.saturating_add(len) <= r.start + r.len)
        .ok_or_else(|| {
            Error::invalid(
                "host copy",
                format!(
                    "{len} bytes at {ptr:#x} are not in page-locked memory (PinnedBuffer, \
                     HostRegistration)"
                ),
            )
        })?;
    let (_, base) = range.at.iter().find(|(k, _)| *k == key(device)).ok_or_else(|| {
        Error::invalid(
            "host copy",
            format!(
                "the page-locked memory at {ptr:#x} was locked for other devices, or before \
                 device {} was opened",
                device.ordinal()
            ),
        )
    })?;
    Ok(base.offset((ptr - range.start) as u64))
}

/// Whether `device` reaches the `len` bytes at `ptr`: they lie in locked host memory that was
/// imported into it, or is its own ([`PinnedBuffer::for_device`], [`PinnedBuffer::allocated`]).
/// Where several devices share a mixture's RAM tier and one takes no host pages, the others'
/// pieces are not reachable from it (#438).
pub fn reaches(device: &Device, ptr: *const u8, len: usize) -> bool {
    address(device, ptr as usize, len).is_ok()
}

/// Page-locked host memory, freed when dropped: `len` zeroed bytes that every device open
/// when it was made copies from and to on its streams (CUDA's portable `cuMemHostAlloc`), or
/// one device ([`PinnedBuffer::for_device`]). It counts against a ledger of host RAM as device
/// memory counts against VRAM.
///
/// Where one device uses it, it is memory the driver allocates and the host maps; where
/// several do, host pages that each imports (the module's documentation says why); a device of
/// AMD's drivers is among them only for a [`PinnedBuffer::shared`].
pub struct PinnedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    /// Whether the memory is host pages imported into the devices.
    imported: bool,
    /// The buffers on the devices; the pages of an import are dropped after them.
    _imports: Imports,
    _pages: Option<Arc<HostPages>>,
}

// SAFETY: the buffer owns its memory exclusively, like a `Box<[u8]>`; the devices that import
// it write it only where the caller enqueued a copy.
unsafe impl Send for PinnedBuffer {}
// SAFETY: shared access only hands out `&[u8]`.
unsafe impl Sync for PinnedBuffer {}

impl std::fmt::Debug for PinnedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedBuffer").field("len", &self.len).finish()
    }
}

impl PinnedBuffer {
    /// Allocates `len` zeroed, page-locked bytes for the open devices, `device` among them.
    /// Where `device` is the only one open, or takes no host pages of the caller's
    /// ([`Device::imports_host_pages`]: AMD's drivers, #438), they are its own
    /// ([`PinnedBuffer::for_device`]): the other devices do not copy from them. Else every
    /// device that takes host pages imports them. A buffer that several devices copy from is
    /// [`PinnedBuffer::shared`].
    pub fn new(device: &Device, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::invalid("pinned allocation", "a buffer of 0 bytes was requested"));
        }
        let devices = Device::open_devices();
        let open: Vec<usize> = devices.iter().map(key).collect();
        if only(&open, key(device)) || !device.imports_host_pages() {
            return Self::for_device(device, len);
        }
        let mut refs: Vec<&Device> = devices.iter().filter(|d| d.imports_host_pages()).collect();
        if !open.contains(&key(device)) {
            refs.push(device);
        }
        Self::imported(&refs, len, Device::imports_host_pages)
    }

    /// Allocates `len` zeroed, page-locked bytes that every device open copies from and to
    /// (the step record of a model over several devices, which each device thread reads).
    /// Where `device` is the only one open it is its own ([`PinnedBuffer::for_device`]); else
    /// every device that can import host pages at all imports them, also one of AMD's drivers
    /// (whose rule is to take no host pages of the caller's, #438): a device left out would copy
    /// from them by no address. Only a buffer of a few bytes per step belongs here, as an
    /// import costs RADV's every submission the more the larger it is; every other buffer is
    /// [`PinnedBuffer::new`].
    pub fn shared(device: &Device, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::invalid("pinned allocation", "a buffer of 0 bytes was requested"));
        }
        let devices = Device::open_devices();
        let open: Vec<usize> = devices.iter().map(key).collect();
        if only(&open, key(device)) || !device.can_import_host() {
            return Self::for_device(device, len);
        }
        let mut refs: Vec<&Device> = devices.iter().filter(|d| d.can_import_host()).collect();
        if !open.contains(&key(device)) {
            refs.push(device);
        }
        Self::imported(&refs, len, Device::can_import_host)
    }

    /// `len` zeroed bytes of host pages that the open devices `takes` import.
    fn imported(refs: &[&Device], len: usize, takes: fn(&Device) -> bool) -> Result<Self> {
        let pages = Arc::new(HostPages::new(refs, len)?);
        // SAFETY: the pages live as long as the imports (both are fields of the value), and
        // are aligned for every device's imports.
        let imports = unsafe { Imports::new(pages.as_ptr(), pages.len(), Some(&pages), takes)? };
        let ptr = NonNull::new(pages.as_ptr()).expect("allocated pages");
        Ok(Self { ptr, len, imported: true, _imports: imports, _pages: Some(pages) })
    }

    /// Allocates `len` zeroed, page-locked bytes that only `device` copies from and to: memory
    /// the driver allocates and the host maps, which costs the device's submissions nothing
    /// (an import of host pages costs RADV's every submission, `DeviceBuffer::host`). A copy
    /// on another device's stream is refused.
    pub fn for_device(device: &Device, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::invalid("pinned allocation", "a buffer of 0 bytes was requested"));
        }
        let (buffer, ptr) = DeviceBuffer::host(device, len)?;
        let imports = Imports::enter(ptr.as_ptr() as usize, len, vec![buffer])?;
        Ok(Self { ptr, len, imported: false, _imports: imports, _pages: None })
    }

    /// Allocates `len` bytes that only `device` copies from and to, in the driver's memory in a
    /// type the CPU caches: for the pieces of the RAM tier and of the far pool on a device that
    /// takes no host pages ([`Device::host_rule`], #438), where the caller cannot lock memory of
    /// its own. The CPU reads and writes it at the speed of RAM at [`PinnedBuffer::as_ptr`],
    /// and the device's kernels read and write it over the bus at [`PinnedBuffer::device_ptr`].
    /// Zeroed for [`HostFill::Zero`]; for [`HostFill::Any`] the pages are not touched, and the
    /// caller writes a byte before anything reads it. A device without a cached host-visible
    /// memory type is refused by name. A copy on another device's stream is refused.
    pub fn allocated(device: &Device, len: usize, fill: HostFill) -> Result<Self> {
        if len == 0 {
            return Err(Error::invalid("pinned allocation", "a buffer of 0 bytes was requested"));
        }
        let (buffer, ptr) = DeviceBuffer::host_cached(device, len, fill)?;
        let imports = Imports::enter(ptr.as_ptr() as usize, len, vec![buffer])?;
        Ok(Self { ptr, len, imported: false, _imports: imports, _pages: None })
    }

    /// The address of the buffer for the kernels of `device`, which read and write it over the
    /// bus through it (as [`HostRegistration::mapped`] gives one; CUDA's mapped page-locked
    /// memory). `device` must be one the buffer was allocated for.
    pub fn device_ptr(&self, device: &Device) -> Result<DevicePtr> {
        address(device, self.ptr.as_ptr() as usize, self.len)
    }

    /// Whether the memory is host pages that the devices import, rather than one device's
    /// memory that the host maps.
    pub fn is_import(&self) -> bool {
        self.imported
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

/// Whether the device `device` (a key of [`RANGES`]) is the only one of the `open` devices, or
/// none is open: memory for the open devices is then memory for it alone.
fn only(open: &[usize], device: usize) -> bool {
    open.iter().all(|&k| k == device)
}

impl Deref for PinnedBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the memory holds at least `len` zeroed bytes owned by `self`; a device writes
        // them only through a copy the caller enqueued and waited for.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for PinnedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `deref`, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

/// Existing host memory that was locked in place for the devices, unlocked when dropped
/// (CUDA's `cuMemHostRegister`): the engine's large chunks become a source and a target of
/// copies without a second copy in RAM. Memory mapped without write access (a model file
/// mapped read-only, CUDA's `read_only`) is refused by name: Vulkan has no read-only import.
pub struct HostRegistration {
    _imports: Imports,
}

// SAFETY: the registration is a set of imports that may be dropped on any thread.
unsafe impl Send for HostRegistration {}

impl std::fmt::Debug for HostRegistration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostRegistration").finish_non_exhaustive()
    }
}

impl HostRegistration {
    /// Locks `len` bytes at `ptr` for the open devices, `device` among them. `read_only`
    /// is CUDA's flag for memory that cannot be written, which Vulkan's import does not have:
    /// such memory is refused with [`Error::Unsupported`] before anything is tried. (Tried
    /// on the NVIDIA driver, 615.78 on 2026-11-30, the import of a read-only file mapping
    /// failed as "out of device memory", and after the mapping was unmapped every later
    /// allocation of the process on that device failed the same way.)
    ///
    /// # Safety
    ///
    /// The range must stay mapped and unchanged in layout until the returned value is
    /// dropped, and `ptr` must be aligned to the page size with `len` a multiple of it.
    pub unsafe fn new(
        device: &Device,
        ptr: *const u8,
        len: usize,
        read_only: bool,
    ) -> Result<Self> {
        crate::memory::check_imports_host(device)?;
        if read_only {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: "memory mapped without write access cannot be locked: \
                         VK_EXT_external_memory_host has no read-only import"
                    .into(),
            });
        }
        // SAFETY: the caller's guarantee.
        let imports =
            unsafe { Imports::new(ptr.cast_mut(), len, None, Device::imports_host_pages)? };
        Ok(Self { _imports: imports })
    }

    /// Locks `len` bytes at `ptr` and gives their address for the kernels of `device`, which
    /// read and write the memory over the bus through it. (On CUDA the address is the same on
    /// every device; here each device has its own, and this is `device`'s.)
    ///
    /// # Safety
    ///
    /// As for [`HostRegistration::new`].
    pub unsafe fn mapped(device: &Device, ptr: *mut u8, len: usize) -> Result<(Self, DevicePtr)> {
        // SAFETY: the caller's guarantee.
        let registration = unsafe { Self::new(device, ptr, len, false)? };
        let at = address(device, ptr as usize, len)?;
        Ok((registration, at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_for_the_open_devices_is_one_devices_own_where_it_is_the_only_one() {
        // The only device open, or none open yet: the buffer is the device's own memory.
        assert!(only(&[7], 7));
        assert!(only(&[], 7));
        assert!(only(&[7, 7], 7));
        // Another device is open: the buffer is host pages that both import.
        assert!(!only(&[7, 9], 7));
        assert!(!only(&[9], 7));
    }
}
