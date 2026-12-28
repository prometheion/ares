//! Devices and their contexts.

use std::cell::Cell;
use std::ffi::{c_char, c_int};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::driver::{Driver, Vendor, driver, driver_of};
use crate::error::{Error, Result};
use crate::hip::{self, Gfx};
use crate::sys::*;

/// Where a device sits on the PCI bus. Two devices behind the same host
/// bridge can exchange data directly when the driver allows peer access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
}

impl fmt::Display for PciAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}:{:02x}:{:02x}.0", self.domain, self.bus, self.device)
    }
}

/// What the driver reports about a device without opening it. Reading this
/// allocates nothing on the device.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// The driver's index of the device.
    pub ordinal: u32,
    pub name: String,
    pub uuid: [u8; 16],
    /// Compute capability `(major, minor)`: (8, 9) is an RTX 40 card. (0, 0) for an AMD card.
    pub compute_capability: (u32, u32),
    /// The target of an AMD card; `None` for NVIDIA's.
    pub gfx: Option<Gfx>,
    /// Total device memory in bytes.
    pub total_memory: u64,
    pub pci: PciAddress,
    /// Number of streaming multiprocessors.
    pub multiprocessors: u32,
    /// Width of the memory interface in bits and its peak clock in kHz; their
    /// product bounds the memory bandwidth, which bounds decode speed.
    pub memory_bus_width_bits: u32,
    pub memory_clock_khz: u32,
    /// The most shared memory in bytes one thread block can ask for when the
    /// kernel opts in (`Function::allow_dynamic_shared`): 48 KiB is what a
    /// launch gets without it. 99 KiB on an RTX 30, 40 or 50 card, 64 KiB on an
    /// RTX 20 or GTX 16 card (Turing) and in a test build of Turing's paths
    /// ([`TURING_PATHS`]).
    pub max_shared_per_block_optin: u32,
    /// Size of the L2 cache in bytes: 36 MiB on an RTX 4070, 3 MiB on an RTX 3060.
    pub l2_cache_bytes: u32,
}

/// The GPU classes this build runs, as compute capabilities `(major, minor)`:
/// those `build.rs` compiled machine code for. By default Ampere (8.6, RTX 30),
/// Ada (8.9, RTX 40) and Blackwell (12.0, RTX 50), the classes the engine was
/// tested on; a developer's build may name others in `ARES_CUDA_ARCHS`. A
/// device of any other class is refused when it is opened
/// ([`DeviceInfo::check_class`]).
pub const BUILT_CLASSES: &[(u32, u32)] = include!(concat!(env!("OUT_DIR"), "/classes.rs"));

/// The AMD targets this build has machine code for (`build.rs`): exact ones (`gfx1201`) and
/// generic ones, which every card of a generation runs (`gfx12-generic`). Empty in a build
/// without ROCm's compiler.
pub const BUILT_GFX: &[&str] = include!(concat!(env!("OUT_DIR"), "/gfx.rs"));

/// The AMD targets, as [`BUILT_GFX`] names them, whose cards have shown that they compute right
/// through HIP (a passed self-check and a real model on a card of that generation) and that they
/// finish no fewer turns than through Vulkan, alone and with several agents. The server takes HIP
/// by itself only for these; for the others the operator names it, and Vulkan runs them
/// otherwise. RDNA 4: an RX 9070 XT, 1.5 to 1.6 times as many turns a minute as through Vulkan
/// with four agents (`docs/dev/experiments/hip-decode.md`, #514). RDNA 3 and RDNA 2 have run on no card.
pub const TESTED_GFX: &[&str] = &["gfx12-generic"];

/// Whether this is a test build of the Turing paths (`ARES_CUDA_TURING_PATHS=1`, see
/// `build.rs`): every class's machine code takes the paths the kernels have for Turing (7.5),
/// and the crate makes the choices it makes on a Turing card ([`DeviceInfo::turing_paths`]),
/// so that a newer card runs them against the reference.
pub const TURING_PATHS: bool = cfg!(ares_turing_paths);

/// The most shared memory a block of a Turing card (7.5) may ask for: 64 KiB.
pub const TURING_SHARED_PER_BLOCK: u32 = 64 << 10;

impl DeviceInfo {
    /// Whether this build runs the device: its compute capability is one of
    /// [`BUILT_CLASSES`] exactly. A device of another class is refused with
    /// [`Error::UntestedClass`], also where machine code of an older class
    /// would run (8.6 code on an 8.7 Jetson Orin): nobody ran it there.
    pub fn check_class(&self) -> Result<()> {
        match self.gfx {
            Some(gfx) => check_gfx(self, gfx, BUILT_GFX),
            None => check_class(self, BUILT_CLASSES),
        }
    }

    /// Whether the kernels take their Turing paths on this device: a Turing card (7.5), or
    /// any card in a test build of those paths ([`TURING_PATHS`]). Where the host chooses for
    /// the kernels (the shapes of the attention, the tiles of the weight kernels), it chooses
    /// what fits Turing then. An AMD card takes them too (`kernels/turing.cuh`).
    pub fn turing_paths(&self) -> bool {
        self.compute_capability == (7, 5) || TURING_PATHS || self.gfx.is_some()
    }

    /// Whose device it is.
    pub fn vendor(&self) -> Vendor {
        if self.gfx.is_some() { Vendor::Amd } else { Vendor::Nvidia }
    }

    /// Whether the device is a GPU in the processor, whose memory is the system's. None of the
    /// NVIDIA classes this crate runs is.
    pub fn is_integrated(&self) -> bool {
        self.gfx.is_some_and(Gfx::is_integrated)
    }

    /// The device's class in words: its generation, compute capability and cards, "Ada (8.9,
    /// RTX 40)".
    pub fn class_name(&self) -> String {
        match self.gfx {
            Some(gfx) => gfx.class_name(),
            None => class_name(self.compute_capability),
        }
    }
}

fn check_gfx(info: &DeviceInfo, gfx: Gfx, built: &[&str]) -> Result<()> {
    if gfx.runs(built) {
        return Ok(());
    }
    Err(Error::UntestedGfx {
        ordinal: info.ordinal,
        name: info.name.clone(),
        gfx: gfx.class_name(),
        built: if built.is_empty() { "no AMD target".to_owned() } else { built.join(", ") },
    })
}

fn check_class(info: &DeviceInfo, built: &[(u32, u32)]) -> Result<()> {
    if built.contains(&info.compute_capability) {
        return Ok(());
    }
    let names: Vec<String> = built.iter().map(|class| class_name(*class)).collect();
    let built = match names.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        None => "no class".to_owned(),
    };
    Err(Error::UntestedClass {
        ordinal: info.ordinal,
        name: info.name.clone(),
        major: info.compute_capability.0,
        minor: info.compute_capability.1,
        built,
    })
}

/// A class in words: its generation and compute capability, and the cards of
/// the classes the engine was or is to be tested on: "Ada (8.9, RTX 40)".
fn class_name((major, minor): (u32, u32)) -> String {
    let (generation, cards) = match (major, minor) {
        (7, 5) => ("Turing", ", RTX 20, GTX 16"),
        (8, 6) => ("Ampere", ", RTX 30"),
        (8, 9) => ("Ada", ", RTX 40"),
        (12, 0) => ("Blackwell", ", RTX 50"),
        (8, _) => ("Ampere", ""),
        (9, _) => ("Hopper", ""),
        (10..=12, _) => ("Blackwell", ""),
        _ => return format!("compute capability {major}.{minor}"),
    };
    format!("{generation} ({major}.{minor}{cards})")
}

/// How a thread waits for the device when it synchronises.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Wait {
    /// Spin on a core. Lowest latency; the choice for the threads that drive
    /// a device during inference.
    #[default]
    Spin,
    /// Yield the core between polls.
    Yield,
    /// Sleep until the device interrupts. For threads that wait rarely.
    Block,
}

/// The number of devices the driver reports.
pub fn device_count() -> Result<u32> {
    count(driver()?)
}

fn count(driver: &Driver) -> Result<u32> {
    let mut count: c_int = 0;
    // SAFETY: the pointer is valid for the write of one int.
    driver.check("cuDeviceGetCount", unsafe { (driver.api.device_get_count)(&mut count) })?;
    Ok(count.max(0) as u32)
}

/// Describes every device of the vendor whose cards the process drives without opening any of
/// them.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    describe_all(driver()?)
}

/// Describes every device of `vendor` without opening any of them and without deciding whose
/// cards the process drives ([`crate::choose_vendor`]).
pub fn devices_of(vendor: Vendor) -> Result<Vec<DeviceInfo>> {
    describe_all(driver_of(vendor)?)
}

fn describe_all(driver: &Driver) -> Result<Vec<DeviceInfo>> {
    (0..count(driver)?).map(|ordinal| Ok(describe(driver, ordinal)?.1)).collect()
}

fn describe(driver: &Driver, ordinal: u32) -> Result<(CUdevice, DeviceInfo)> {
    let count = count(driver)?;
    if ordinal >= count {
        return Err(Error::NoSuchDevice { vendor: driver.vendor(), ordinal, count });
    }
    let api = &driver.api;
    let mut handle: CUdevice = 0;
    // SAFETY: the pointer is valid for the write of one handle.
    driver.check("cuDeviceGet", unsafe { (api.device_get)(&mut handle, ordinal as c_int) })?;

    let mut name = [0 as c_char; 128];
    // SAFETY: the buffer is valid for `len` bytes; the driver NUL-terminates.
    driver.check("cuDeviceGetName", unsafe {
        (api.device_get_name)(name.as_mut_ptr(), name.len() as c_int, handle)
    })?;
    let name: Vec<u8> = name.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();

    let mut uuid = [0u8; 16];
    // SAFETY: the pointer is valid for the write of 16 bytes.
    driver.check("cuDeviceGetUuid", unsafe { (api.device_get_uuid)(&mut uuid, handle) })?;

    let mut total_memory = 0usize;
    // SAFETY: the pointer is valid for the write of one size.
    let code = unsafe { (api.device_total_mem)(&mut total_memory, handle) };
    driver.check("cuDeviceTotalMem", code)?;

    let attribute = |id: c_int| -> Result<u32> {
        let mut value: c_int = 0;
        // SAFETY: the pointer is valid for the write of one int.
        driver.check("cuDeviceGetAttribute", unsafe {
            (api.device_get_attribute)(&mut value, id, handle)
        })?;
        Ok(value.max(0) as u32)
    };

    let gfx = match driver.vendor() {
        Vendor::Nvidia => None,
        Vendor::Amd => match hip::gfx(handle) {
            Ok(gfx) => gfx,
            Err(code) => {
                return Err(driver.check("hipGetDevicePropertiesR0600", code).unwrap_err());
            }
        },
    };

    let info = DeviceInfo {
        ordinal,
        name: String::from_utf8_lossy(&name).into_owned(),
        uuid,
        compute_capability: (
            attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ),
        gfx,
        total_memory: total_memory as u64,
        pci: PciAddress {
            domain: attribute(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)?,
            bus: attribute(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?,
            device: attribute(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?,
        },
        multiprocessors: attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        memory_bus_width_bits: attribute(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?,
        memory_clock_khz: attribute(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?,
        max_shared_per_block_optin: shared_per_block(attribute(
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )?),
        l2_cache_bytes: attribute(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?,
    };
    Ok((handle, info))
}

/// The shared memory per block a device's kernels may take: what the driver reports, and in a
/// test build of the Turing paths at most Turing's, so that each choice made from it is the one
/// a Turing card gets.
fn shared_per_block(reported: u32) -> u32 {
    if TURING_PATHS { reported.min(TURING_SHARED_PER_BLOCK) } else { reported }
}

/// Whether the engine may let `from` read and write the memory of `to` directly
/// (peer access over PCIe), and the driver's rank of that link (higher is
/// faster; 0 when unsupported). Opens neither device.
///
/// It is what the driver says ([`driver_peer_access`]), but for AMD's cards, where it is false:
/// the kernels of the direct route wait in a loop for a word in their own VRAM that the other
/// card writes, and HIP promises such writes to be seen only from the next launch on. A card has
/// yet to show whether they are (#514).
pub fn peer_access(from: u32, to: u32) -> Result<(bool, u32)> {
    let (access, rank) = driver_peer_access(from, to)?;
    Ok((access && driver()?.vendor() == Vendor::Nvidia, rank))
}

/// What the driver says of the direct link from `from` to `to`, as [`peer_access`] gives it.
pub fn driver_peer_access(from: u32, to: u32) -> Result<(bool, u32)> {
    let driver = driver()?;
    let (from, _) = describe(driver, from)?;
    let (to, _) = describe(driver, to)?;
    let mut supported: c_int = 0;
    // SAFETY: the pointer is valid for the write of one int.
    driver.check("cuDeviceCanAccessPeer", unsafe {
        (driver.api.device_can_access_peer)(&mut supported, from, to)
    })?;
    let mut rank: c_int = 0;
    // SAFETY: as above. A failure here only means the attribute is unknown.
    let known = unsafe {
        (driver.api.device_get_p2p_attribute)(
            &mut rank,
            CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
            from,
            to,
        )
    } == CUDA_SUCCESS;
    let mut access: c_int = supported;
    // SAFETY: as above.
    let _ = unsafe {
        (driver.api.device_get_p2p_attribute)(
            &mut access,
            CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED,
            from,
            to,
        )
    };
    Ok((supported != 0 && access != 0, if known { rank.max(0) as u32 } else { 0 }))
}

/// Memory of an opened device right now.
#[derive(Clone, Copy, Debug)]
pub struct MemInfo {
    pub free: u64,
    pub total: u64,
}

struct Inner {
    info: DeviceInfo,
    handle: CUdevice,
    context: CUcontext,
    /// Distinguishes this opening of the device from earlier ones, whose
    /// context may have had the same address.
    generation: u64,
}

// SAFETY: a CUDA context may be used from any thread, and the driver API is
// thread-safe; the raw pointer is only an opaque handle.
unsafe impl Send for Inner {}
// SAFETY: as above.
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Ok(driver) = driver() {
            // SAFETY: this handle retained the primary context exactly once.
            unsafe { (driver.api.primary_ctx_release)(self.handle) };
        }
    }
}

/// An opened device: its primary context, shared by clones of this handle.
///
/// Opening a device creates its context, which takes device memory (a few
/// hundred MiB) for as long as any clone, buffer, stream or module of the
/// device is alive.
#[derive(Clone)]
pub struct Device(Arc<Inner>);

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Device({}: {})", self.0.info.ordinal, self.0.info.name)
    }
}

static GENERATION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The generation of the device whose context is current on this thread.
    static CURRENT: Cell<u64> = const { Cell::new(0) };
}

impl Device {
    /// Opens device `ordinal`. `wait` chooses how threads wait for it.
    /// Refused for a device of a class this build does not run
    /// ([`DeviceInfo::check_class`]).
    pub fn open(ordinal: u32, wait: Wait) -> Result<Self> {
        let driver = driver()?;
        let (handle, info) = describe(driver, ordinal)?;
        info.check_class()?;
        let flags = match wait {
            Wait::Spin => 1,
            Wait::Yield => 2,
            Wait::Block => 4,
        };
        // SAFETY: plain value arguments.
        let code = unsafe { (driver.api.primary_ctx_set_flags)(handle, flags) };
        // An active primary context keeps the flags it was created with.
        if code != CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE {
            driver.check("cuDevicePrimaryCtxSetFlags", code)?;
        }
        if let Some(why) = crate::driver::devices_lost() {
            return Err(Error::DevicesLost(why));
        }
        let mut context: CUcontext = std::ptr::null_mut();
        // SAFETY: the pointer is valid for the write of one handle.
        driver.check("cuDevicePrimaryCtxRetain", unsafe {
            (driver.api.primary_ctx_retain)(&mut context, handle)
        })?;
        if info.gfx.is_some() {
            crate::amdgpu::opened(info.pci);
        }
        let generation = GENERATION.fetch_add(1, Ordering::Relaxed);
        Ok(Self(Arc::new(Inner { info, handle, context, generation })))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    pub fn ordinal(&self) -> u32 {
        self.0.info.ordinal
    }

    pub(crate) fn context(&self) -> CUcontext {
        self.0.context
    }

    /// Makes this device's context current on the calling thread and returns
    /// the driver. Every call that needs a context goes through here; the
    /// thread-local cache makes the common case (a thread that stays on one
    /// device) a comparison instead of a driver call.
    ///
    /// The cache assumes nothing else in the process changes the thread's
    /// CUDA context, which holds as long as this crate is the only CUDA user.
    pub(crate) fn bind(&self) -> Result<&'static Driver> {
        let driver = driver()?;
        if CURRENT.get() != self.0.generation {
            // SAFETY: the context is alive while `self` is.
            driver.check("cuCtxSetCurrent", unsafe {
                (driver.api.ctx_set_current)(self.0.context)
            })?;
            CURRENT.set(self.0.generation);
        }
        Ok(driver)
    }

    /// Free and total memory of the device as the driver sees it now. Other
    /// processes on the device count against `free`. Device memory given back
    /// while a job runs is freed first ([`crate::gate::settle`]).
    pub fn mem_info(&self) -> Result<MemInfo> {
        crate::gate::settle();
        let driver = self.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: both pointers are valid for the write of one size.
        let code = unsafe { (driver.api.mem_get_info)(&mut free, &mut total) };
        driver.check("cuMemGetInfo", code)?;
        let mut free = free as u64;
        // HIP does not count what programs that draw hold on the card, and the amdgpu driver not
        // what the compute driver keeps back for page tables: the less of the two is free.
        if self.info().gfx.is_some()
            && let Some(seen) = crate::amdgpu::free_once_wiped(self.info().pci)
        {
            free = free.min(seen);
        }
        Ok(MemInfo { free, total: total as u64 })
    }

    /// Notes that `bytes` of the device's memory were freed just now: on AMD's cards
    /// [`Device::mem_info`] waits for them.
    pub(crate) fn gave_back(&self, bytes: u64) {
        if self.info().gfx.is_some() {
            crate::amdgpu::gave_back(self.info().pci, bytes);
        }
    }

    /// What the engine may still take of this device: what the driver reports
    /// free, less the reserve the server keeps there for other programs, and
    /// under a cap no more than the cap leaves beside what the process holds
    /// there ([`crate::vram`]). Every plan asks this, not [`Device::mem_info`].
    /// A cap needs a count of what the process holds ([`crate::device_use`]).
    pub fn room(&self) -> Result<u64> {
        let free = self.mem_info()?.free;
        let limit = crate::vram::vram_limit(self.ordinal());
        let own = match limit {
            Some(crate::vram::VramLimit::Cap(_)) => {
                Some(crate::nvml::device_use(self.info().pci)?.own)
            }
            _ => None,
        };
        crate::vram::room_under(free, limit, own).ok_or_else(|| {
            Error::Nvml("the cap of a device needs what the process holds there".into())
        })
    }

    /// What a plan could take of the device if nothing else held any of it
    /// ([`crate::vram::room_of_whole`]): the same from one load to the next.
    pub fn room_of_whole(&self) -> Result<u64> {
        let total = self.mem_info()?.total;
        Ok(crate::vram::room_of_whole(total, crate::vram::vram_limit(self.ordinal())))
    }

    /// Waits until everything submitted to the device has finished.
    pub fn synchronize(&self) -> Result<()> {
        let driver = self.bind()?;
        // SAFETY: a context is current.
        driver.check("cuCtxSynchronize", unsafe { (driver.api.ctx_synchronize)() })
    }

    /// Lets this device's context address the memory of `peer` directly.
    /// Needed once per direction before peer copies between the two.
    pub fn enable_peer_access(&self, peer: &Device) -> Result<()> {
        let driver = self.bind()?;
        // SAFETY: both contexts are alive; flags must be 0.
        let code = unsafe { (driver.api.ctx_enable_peer_access)(peer.context(), 0) };
        if code == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Ok(());
        }
        driver.check("cuCtxEnablePeerAccess", code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(compute_capability: (u32, u32)) -> DeviceInfo {
        DeviceInfo {
            ordinal: 1,
            name: "Test Card".to_owned(),
            uuid: [0; 16],
            compute_capability,
            gfx: None,
            total_memory: 12 << 30,
            pci: PciAddress { domain: 0, bus: 1, device: 0 },
            multiprocessors: 46,
            memory_bus_width_bits: 192,
            memory_clock_khz: 10_501_000,
            max_shared_per_block_optin: 101_376,
            l2_cache_bytes: 36 << 20,
        }
    }

    #[test]
    fn only_the_built_classes_run() {
        let built = [(8, 6), (8, 9)];
        for runs in [(8, 6), (8, 9)] {
            assert!(check_class(&card(runs), &built).is_ok(), "{runs:?}");
        }
        // 8.7 could run the 8.6 machine code, 8.0, 12.0 and 7.5 are classes CUDA 13 builds
        // for, 7.0 and 6.1 are below what the kernels compile for: none of them was built.
        for refused in [(8, 7), (8, 0), (8, 8), (12, 0), (12, 1), (9, 0), (7, 5), (7, 0), (6, 1)] {
            let error = check_class(&card(refused), &built).unwrap_err();
            assert!(matches!(error, Error::UntestedClass { .. }), "{refused:?}: {error:?}");
        }
        assert_eq!(
            check_class(&card((8, 7)), &built).unwrap_err().to_string(),
            "device 1 (Test Card) has compute capability 8.7, a class this build does not run: \
             CUDA runs only on tested GPU classes, and this build has machine code for Ampere \
             (8.6, RTX 30) and Ada (8.9, RTX 40). Other GPUs run through the Vulkan backend \
             (--backend vulkan), which runs the dense Qwen3.5 and Qwen3.8 models (qwen35) on one \
             device"
        );
    }

    #[test]
    fn a_class_named_in_the_build_runs_and_is_named_in_the_refusal() {
        let built = [(8, 6), (8, 9), (12, 0)];
        assert!(check_class(&card((12, 0)), &built).is_ok());
        let message = check_class(&card((7, 5)), &built).unwrap_err().to_string();
        assert!(
            message.contains(
                "machine code for Ampere (8.6, RTX 30), Ada (8.9, RTX 40) and Blackwell (12.0, \
                 RTX 50)."
            ),
            "{message}"
        );
        let built = [(8, 0), (9, 0), (10, 3)];
        let message = check_class(&card((8, 9)), &built).unwrap_err().to_string();
        assert!(
            message.contains("machine code for Ampere (8.0), Hopper (9.0) and Blackwell (10.3)."),
            "{message}"
        );
        // Turing is built when ARES_CUDA_ARCHS names 75, and then runs.
        let built = [(7, 5), (8, 9)];
        assert!(check_class(&card((7, 5)), &built).is_ok());
        let message = check_class(&card((7, 0)), &built).unwrap_err().to_string();
        assert!(
            message
                .contains("machine code for Turing (7.5, RTX 20, GTX 16) and Ada (8.9, RTX 40)."),
            "{message}"
        );
    }

    #[test]
    fn an_amd_card_runs_the_targets_built_and_the_turing_paths() {
        let card = DeviceInfo { gfx: Some(Gfx(0x1201)), ..card((0, 0)) };
        assert!(check_gfx(&card, Gfx(0x1201), &["gfx12-generic"]).is_ok());
        let refused = check_gfx(&card, Gfx(0x1201), &["gfx11-generic"]).unwrap_err().to_string();
        assert!(
            refused.contains("is RDNA 4 (gfx1201, RX 9070)")
                && refused.contains("machine code for gfx11-generic."),
            "{refused}"
        );
        let none = check_gfx(&card, Gfx(0x1201), &[]).unwrap_err().to_string();
        assert!(none.contains("machine code for no AMD target."), "{none}");
        assert_eq!(card.check_class().is_ok(), Gfx(0x1201).runs(BUILT_GFX));
        assert!(card.turing_paths());
        assert_eq!(card.class_name(), "RDNA 4 (gfx1201, RX 9070)");
        // What the server takes by itself is machine code the default build has.
        for tested in TESTED_GFX {
            assert!(tested.ends_with("-generic"), "{tested}");
        }
    }

    #[test]
    fn a_turing_card_takes_the_turing_paths() {
        assert!(card((7, 5)).turing_paths());
        assert_eq!(card((7, 5)).class_name(), "Turing (7.5, RTX 20, GTX 16)");
        // Newer cards take them only in a test build of those paths.
        for newer in [(8, 6), (8, 9), (12, 0)] {
            assert_eq!(card(newer).turing_paths(), TURING_PATHS, "{newer:?}");
        }
    }

    /// A test build of the Turing paths holds the device to Turing's shared memory per block.
    #[test]
    fn a_test_build_of_the_turing_paths_has_turings_shared_memory() {
        if !TURING_PATHS || std::env::var_os("ARES_TEST_CUDA").is_none() {
            return;
        }
        for info in devices().unwrap() {
            assert!(info.max_shared_per_block_optin <= TURING_SHARED_PER_BLOCK, "{info:?}");
        }
    }

    #[test]
    fn this_build_runs_what_it_built() {
        // A build without the CUDA toolkit (`build.rs`) built no class and refuses them all.
        if BUILT_CLASSES.is_empty() {
            assert!(card((8, 6)).check_class().is_err() && card((8, 9)).check_class().is_err());
            return;
        }
        for class in BUILT_CLASSES {
            assert!(card(*class).check_class().is_ok(), "{class:?}");
        }
        // Below Turing nothing is built (`build.rs` refuses it).
        assert!(card((7, 0)).check_class().is_err() && card((6, 1)).check_class().is_err());
    }
}
