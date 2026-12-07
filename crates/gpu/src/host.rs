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

    /// `len` bytes of page-locked memory that every device of the backend copies from and to
    /// (`ares_cuda::PinnedBuffer::new`, `ares_vulkan::PinnedBuffer::new`).
    pub fn pinned(&self, len: usize) -> Result<HostPinned> {
        Ok(match self {
            HostDevice::Cuda(device) => {
                HostPinned::Cuda(ares_cuda::PinnedBuffer::new(device, len)?)
            }
            HostDevice::Vulkan(device) => {
                HostPinned::Vulkan(ares_vulkan::PinnedBuffer::new(device, len)?)
            }
        })
    }

    /// `len` bytes of page-locked memory that only this device copies from and to: on Vulkan
    /// the device's own memory that the host maps, which costs its submissions nothing
    /// (`ares_vulkan::PinnedBuffer::for_device`: an import of host pages costs RADV's every
    /// submission, #182); on CUDA [`HostDevice::pinned`].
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
