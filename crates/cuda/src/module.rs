//! Kernel modules and launches.

use std::ffi::{CString, c_void};
use std::sync::Arc;

use crate::calls::Call;
use crate::device::Device;
use crate::driver::Vendor;
use crate::error::{Error, Result};
use crate::memory::DevicePtr;
use crate::stream::Stream;
use crate::sys::*;

/// A module of the engine's kernels as `build.rs` compiled it: a fat binary for NVIDIA's cards
/// and one for AMD's, empty where the build had no compiler for the vendor. [`image!`] makes
/// one by the module's name.
#[derive(Clone, Copy)]
pub(crate) struct Image {
    pub(crate) cuda: &'static [u8],
    pub(crate) hip: &'static [u8],
}

/// Machine code at an address HIP's loader takes without a copy.
#[repr(C, align(4096))]
pub(crate) struct Aligned<T: ?Sized>(pub(crate) T);

/// The [`Image`] of the module `kernels/<name>.cu` (`build.rs`, `MODULES`).
macro_rules! image {
    ($name:literal) => {{
        static HIP: &$crate::module::Aligned<[u8]> = &$crate::module::Aligned(*include_bytes!(
            concat!(env!("OUT_DIR"), "/", $name, ".hipfb")
        ));
        $crate::module::Image {
            cuda: include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".fatbin")),
            hip: &HIP.0,
        }
    }};
}
pub(crate) use image;

struct ModuleInner {
    device: Device,
    raw: CUmodule,
}

// SAFETY: a module handle may be used from any thread.
unsafe impl Send for ModuleInner {}
// SAFETY: as above.
unsafe impl Sync for ModuleInner {}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if let Ok(driver) = self.device.bind() {
            // SAFETY: the handle came from cuModuleLoadData and is unloaded once.
            unsafe { (driver.api.module_unload)(self.raw) };
        }
    }
}

/// Compiled kernels loaded on one device.
#[derive(Clone)]
pub struct Module(Arc<ModuleInner>);

impl std::fmt::Debug for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Module(on {:?})", self.0.device)
    }
}

impl Module {
    /// Loads a module of the engine's kernels: its machine code for the device's vendor.
    pub(crate) fn built(device: &Device, image: &Image) -> Result<Self> {
        Self::load(
            device,
            match device.bind()?.vendor() {
                Vendor::Nvidia => image.cuda,
                Vendor::Amd => image.hip,
            },
        )
    }

    /// Loads a module image (a fat binary, a cubin or NUL-terminated PTX; on an AMD card a
    /// bundle of code objects or one of them).
    /// The driver picks the machine code that fits the device, or compiles
    /// the PTX.
    pub fn load(device: &Device, image: &[u8]) -> Result<Self> {
        let driver = device.bind()?;
        let mut raw: CUmodule = std::ptr::null_mut();
        // SAFETY: `image` is a complete module image; the driver copies what
        // it needs before returning.
        driver.check("cuModuleLoadData", unsafe {
            (driver.api.module_load_data)(&mut raw, image.as_ptr().cast())
        })?;
        Ok(Self(Arc::new(ModuleInner { device: device.clone(), raw })))
    }

    /// The kernel named `name`, [`Error::NoSuchKernel`] where the module has none. The returned
    /// handle keeps the module loaded. The driver may load the kernel's code only now, so on a full
    /// device this can fail for want of memory.
    pub fn function(&self, name: &str) -> Result<Function> {
        let driver = self.0.device.bind()?;
        let c_name = CString::new(name).map_err(|_| Error::NoSuchKernel(name.to_owned()))?;
        let mut raw: CUfunction = std::ptr::null_mut();
        // SAFETY: the name is NUL-terminated and the module is alive.
        let code =
            unsafe { (driver.api.module_get_function)(&mut raw, self.0.raw, c_name.as_ptr()) };
        if code == CUDA_ERROR_NOT_FOUND {
            return Err(Error::NoSuchKernel(name.to_owned()));
        }
        driver.check("cuModuleGetFunction", code)?;
        Ok(Function { _module: self.clone(), raw })
    }
}

/// A kernel that can be launched.
#[derive(Clone, Debug)]
pub struct Function {
    _module: Module,
    raw: CUfunction,
}

// SAFETY: a function handle may be used from any thread.
unsafe impl Send for Function {}
// SAFETY: as above.
unsafe impl Sync for Function {}

/// The most arguments a kernel of this engine takes.
pub const MAX_ARGS: usize = 32;

/// The arguments of one launch, in the kernel's parameter order.
///
/// Each value is kept in its own 8-byte slot and the driver reads as many
/// bytes from it as the kernel's parameter has, so the builder methods must be
/// called with the types the kernel declares.
#[derive(Clone, Copy, Debug, Default)]
pub struct Args {
    slots: [u64; MAX_ARGS],
    len: usize,
}

impl Args {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(mut self, bits: u64) -> Self {
        assert!(self.len < MAX_ARGS, "a kernel takes at most {MAX_ARGS} arguments");
        self.slots[self.len] = bits;
        self.len += 1;
        self
    }

    /// A pointer parameter.
    pub fn ptr(self, value: DevicePtr) -> Self {
        self.push(value.as_raw())
    }

    /// A `uint32_t` parameter.
    pub fn u32(self, value: u32) -> Self {
        self.push(value.into())
    }

    /// An `int32_t` parameter.
    pub fn i32(self, value: i32) -> Self {
        self.push(u64::from(value as u32))
    }

    /// A `uint64_t` parameter.
    pub fn u64(self, value: u64) -> Self {
        self.push(value)
    }

    /// A `float` parameter.
    pub fn f32(self, value: f32) -> Self {
        self.push(value.to_bits().into())
    }
}

impl Function {
    /// Lets launches of this kernel ask for up to `bytes` of dynamic shared
    /// memory per block. A launch gets 48 KiB without this; the limit of the
    /// device is [`DeviceInfo::max_shared_per_block_optin`](crate::DeviceInfo)
    /// (less the kernel's static shared memory). Call it once per function, before
    /// the first launch that needs more.
    pub fn allow_dynamic_shared(&self, bytes: u32) -> Result<()> {
        let driver = self._module.0.device.bind()?;
        let value = i32::try_from(bytes).map_err(|_| Error::Invalid {
            what: "dynamic shared memory",
            detail: format!("{bytes} bytes do not fit the driver's int"),
        })?;
        // SAFETY: the handle came from cuModuleGetFunction and its module is alive.
        driver.check("cuFuncSetAttribute", unsafe {
            (driver.api.func_set_attribute)(
                self.raw,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                value,
            )
        })
    }

    /// How the compiler laid the kernel out: registers per thread and static
    /// shared bytes per block.
    pub fn resources(&self) -> Result<(u32, u32)> {
        Ok((
            self.attribute(CU_FUNC_ATTRIBUTE_NUM_REGS)?,
            self.attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
        ))
    }

    /// The most threads a block of the kernel can have on its device: what its registers
    /// leave of the device's limit.
    pub fn max_threads(&self) -> Result<u32> {
        self.attribute(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    }

    fn attribute(&self, attribute: i32) -> Result<u32> {
        let driver = self._module.0.device.bind()?;
        let mut value: i32 = 0;
        // SAFETY: the pointer is valid for the write of one int.
        driver.check("cuFuncGetAttribute", unsafe {
            (driver.api.func_get_attribute)(&mut value, attribute, self.raw)
        })?;
        Ok(value.max(0) as u32)
    }

    /// How many blocks of `threads` threads with `dynamic_shared` bytes of
    /// dynamic shared memory the driver can keep on one multiprocessor at once.
    pub fn blocks_per_multiprocessor(&self, threads: u32, dynamic_shared: u32) -> Result<u32> {
        let driver = self._module.0.device.bind()?;
        let mut blocks: i32 = 0;
        // SAFETY: the pointer is valid for the write of one int.
        driver.check("cuOccupancyMaxActiveBlocksPerMultiprocessor", unsafe {
            (driver.api.occupancy_max_active_blocks)(
                &mut blocks,
                self.raw,
                threads as i32,
                dynamic_shared as usize,
            )
        })?;
        Ok(blocks.max(0) as u32)
    }

    /// Enqueues one launch of the kernel on `stream`.
    ///
    /// `grid` and `block` are the grid size in blocks and the block size in
    /// threads; `shared_bytes` is the dynamic shared memory per block.
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's parameter list in number, order and
    /// type. Every pointer argument must address live memory that this
    /// kernel may access as it does, for as long as the launch has not run.
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: Args,
    ) -> Result<()> {
        let mut slots = args.slots;
        let mut pointers = [std::ptr::null_mut::<c_void>(); MAX_ARGS];
        for (pointer, slot) in pointers.iter_mut().zip(slots.iter_mut()).take(args.len) {
            *pointer = std::ptr::from_mut(slot).cast();
        }
        // SAFETY: the caller's.
        unsafe { self.launch_pointers(stream, grid, block, shared_bytes, &mut pointers) }
    }

    /// [`Function::launch`] of a kernel whose one parameter is a structure, `args`.
    ///
    /// # Safety
    ///
    /// As [`Function::launch`]: `T` must be the kernel's structure, field by field.
    pub(crate) unsafe fn launch_with<T>(
        &self,
        stream: &Stream,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &T,
    ) -> Result<()> {
        let mut pointers = [std::ptr::from_ref(args).cast_mut().cast::<c_void>()];
        // SAFETY: the caller's; the driver only reads the arguments.
        unsafe { self.launch_pointers(stream, grid, block, shared_bytes, &mut pointers) }
    }

    /// # Safety
    ///
    /// As [`Function::launch`], with a valid pointer to each argument.
    unsafe fn launch_pointers(
        &self,
        stream: &Stream,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        pointers: &mut [*mut c_void],
    ) -> Result<()> {
        let driver = stream.device().bind()?;
        driver.count(|| Call::Launch);
        // SAFETY: the pointer array has one valid entry per kernel parameter
        // (the caller's guarantee) and the driver copies the values before it
        // returns.
        driver.check("cuLaunchKernel", unsafe {
            (driver.api.launch_kernel)(
                self.raw,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_bytes,
                stream.raw(),
                pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}
