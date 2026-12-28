//! What AMD's HIP runtime does otherwise than the CUDA driver API: the adapters of the driver
//! table ([`crate::sys`]) and a device's target.
//!
//! HIP is CUDA's API under other names, and the table takes most of it as it is. Read against
//! the headers of ROCm 10.2 (HIP 7.17) and the runtime's source (ROCm/rocm-systems,
//! `projects/clr/hipamd/src`), it differs in these places:
//!
//! - **Contexts.** HIP has none: a thread has a current device, `hipCtxSynchronize` is not
//!   supported, `hipCtxEnablePeerAccess` does nothing and `hipDevicePrimaryCtxSetFlags` always
//!   fails. A context here is the device's number and one, in a pointer; making it current is
//!   `hipSetDevice`.
//! - **Attributes** of devices and of pairs of devices have other numbers.
//! - **`hipHostRegister`** has one number for "read only" and for "coarse-grained", and takes it
//!   as the second: such memory is coherent only between launches. The flag is left out.
//! - **`hipMemcpyAsync`** wants the kind of the copy (the runtime finds it out by the addresses,
//!   as `cuMemcpyAsync` does), and `hipMemcpyPeerAsync` devices for contexts.
//! - **`hipGraphExecUpdate`** gives its result in two values, not in a struct.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;
use std::sync::OnceLock;

use libloading::Library;

use crate::sys::*;

/// The major version of HIP the crate binds: `libamdhip64.so.7`, ROCm 7 and newer.
pub(crate) const API_MAJOR: u32 = 7;

const INVALID_VALUE: CUresult = 1;
const NOT_INITIALIZED: CUresult = 3;
/// `hipErrorInvalidDevice`.
const INVALID_DEVICE: CUresult = 101;

/// `hipMemcpyDefault`: the runtime takes the direction from the addresses.
const MEMCPY_DEFAULT: c_int = 4;

/// The device attributes of `hipDeviceAttribute_t` the engine asks for, by CUDA's number.
const ATTRIBUTES: [(c_int, c_int); 8] = [
    (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 63),
    (CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, 67),
    (CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, 68),
    (CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, 69),
    (CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, 60),
    (CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, 59),
    (CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, 19),
    // hipDeviceAttributeMaxSharedMemoryPerBlock: a launch may ask for all of it.
    (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 74),
];

/// `hipDeviceProp_tR0600`: its size, and where its `gcnArchName` lies. The struct is fixed by
/// the version in the function's name.
const PROPERTIES_BYTES: usize = 1472;
const ARCH_NAME_AT: usize = 1160;
const ARCH_NAME_BYTES: usize = 256;

/// The functions only the adapters call.
struct Own {
    set_device: unsafe extern "C" fn(c_int) -> CUresult,
    get_device: unsafe extern "C" fn(*mut c_int) -> CUresult,
    set_device_flags: unsafe extern "C" fn(c_uint) -> CUresult,
    get_properties: unsafe extern "C" fn(*mut c_void, c_int) -> CUresult,
    get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CUresult,
    get_p2p_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int, c_int) -> CUresult,
    enable_peer_access: unsafe extern "C" fn(c_int, c_uint) -> CUresult,
    host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult,
    memcpy_async:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, c_int, CUstream) -> CUresult,
    memcpy_peer_async:
        unsafe extern "C" fn(CUdeviceptr, c_int, CUdeviceptr, c_int, usize, CUstream) -> CUresult,
    graph_exec_update:
        unsafe extern "C" fn(CUgraphExec, CUgraph, *mut CUgraphNode, *mut c_int) -> CUresult,
}

static OWN: OnceLock<Own> = OnceLock::new();

/// Binds the functions the adapters call, or returns the name of the first that is missing.
///
/// # Safety
///
/// `library` must be AMD's HIP runtime and stay loaded for the rest of the process.
pub(crate) unsafe fn bind(library: &Library) -> Result<(), &'static str> {
    macro_rules! get {
        ($symbol:literal) => {
            // SAFETY: the library is HIP's, whose symbol of this name has the signature of the
            // field it is stored in (hip_runtime_api.h).
            unsafe { *library.get(concat!($symbol, "\0").as_bytes()).map_err(|_| $symbol)? }
        };
    }
    let own = Own {
        set_device: get!("hipSetDevice"),
        get_device: get!("hipGetDevice"),
        set_device_flags: get!("hipSetDeviceFlags"),
        get_properties: get!("hipGetDevicePropertiesR0600"),
        get_attribute: get!("hipDeviceGetAttribute"),
        get_p2p_attribute: get!("hipDeviceGetP2PAttribute"),
        enable_peer_access: get!("hipDeviceEnablePeerAccess"),
        host_register: get!("hipHostRegister"),
        memcpy_async: get!("hipMemcpyAsync"),
        memcpy_peer_async: get!("hipMemcpyPeerAsync"),
        graph_exec_update: get!("hipGraphExecUpdate"),
    };
    let _ = OWN.set(own);
    Ok(())
}

/// The version `hipRuntimeGetVersion` reports, as `(major, minor)`: 71725222 is 7.17.
pub(crate) fn major_minor(version: i32) -> (u32, u32) {
    let v = version.max(0) as u32;
    (v / 10_000_000, v % 10_000_000 / 100_000)
}

/// The context of device `device`: its number and one, so that none is null.
fn context_of(device: CUdevice) -> CUcontext {
    std::ptr::without_provenance_mut(device as usize + 1)
}

/// The device of a context [`context_of`] made.
fn device_of(context: CUcontext) -> Option<c_int> {
    c_int::try_from(context.addr().checked_sub(1)?).ok()
}

pub(crate) unsafe extern "C" fn device_get_attribute(
    value: *mut c_int,
    attribute: c_int,
    device: CUdevice,
) -> CUresult {
    let Some(own) = OWN.get() else { return NOT_INITIALIZED };
    // An AMD card has no compute capability; its class is its target ([`gfx`]).
    if matches!(
        attribute,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR | CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
    ) {
        // SAFETY: the caller's pointer is valid for the write of one int.
        unsafe { value.write(0) };
        return CUDA_SUCCESS;
    }
    match ATTRIBUTES.iter().find(|(cuda, _)| *cuda == attribute) {
        // SAFETY: as the caller of the table's function guarantees.
        Some((_, hip)) => unsafe { (own.get_attribute)(value, *hip, device) },
        None => INVALID_VALUE,
    }
}

/// HIP counts the attributes of a pair from 0, CUDA from 1, in the same order.
pub(crate) unsafe extern "C" fn device_get_p2p_attribute(
    value: *mut c_int,
    attribute: c_int,
    from: CUdevice,
    to: CUdevice,
) -> CUresult {
    let Some(own) = OWN.get() else { return NOT_INITIALIZED };
    // SAFETY: as the caller of the table's function guarantees.
    unsafe { (own.get_p2p_attribute)(value, attribute - 1, from, to) }
}

/// The flags of a device say how threads wait for it (spin, yield, sleep: CUDA's numbers). They
/// are set for the current device, so the thread's device is changed for the call and put back.
pub(crate) unsafe extern "C" fn primary_ctx_set_flags(device: CUdevice, flags: c_uint) -> CUresult {
    let Some(own) = OWN.get() else { return NOT_INITIALIZED };
    let mut before: c_int = 0;
    // SAFETY: the pointer is valid for one int; the rest are plain values.
    unsafe {
        let code = (own.get_device)(&mut before);
        if code != CUDA_SUCCESS {
            return code;
        }
        let code = (own.set_device)(device);
        if code != CUDA_SUCCESS {
            return code;
        }
        let set = (own.set_device_flags)(flags);
        let back = (own.set_device)(before);
        if set != CUDA_SUCCESS { set } else { back }
    }
}

pub(crate) unsafe extern "C" fn primary_ctx_retain(
    context: *mut CUcontext,
    device: CUdevice,
) -> CUresult {
    if device < 0 {
        return INVALID_DEVICE;
    }
    // SAFETY: the caller's pointer is valid for the write of one handle.
    unsafe { context.write(context_of(device)) };
    CUDA_SUCCESS
}

/// Nothing to give back: HIP keeps a device open until the process ends.
pub(crate) unsafe extern "C" fn primary_ctx_release(_device: CUdevice) -> CUresult {
    CUDA_SUCCESS
}

pub(crate) unsafe extern "C" fn ctx_set_current(context: CUcontext) -> CUresult {
    let (Some(own), Some(device)) = (OWN.get(), device_of(context)) else { return INVALID_DEVICE };
    // SAFETY: a plain value argument.
    unsafe { (own.set_device)(device) }
}

pub(crate) unsafe extern "C" fn ctx_enable_peer_access(peer: CUcontext, flags: c_uint) -> CUresult {
    let (Some(own), Some(device)) = (OWN.get(), device_of(peer)) else { return INVALID_DEVICE };
    // SAFETY: plain value arguments.
    unsafe { (own.enable_peer_access)(device, flags) }
}

pub(crate) unsafe extern "C" fn mem_host_register(
    ptr: *mut c_void,
    len: usize,
    flags: c_uint,
) -> CUresult {
    let Some(own) = OWN.get() else { return NOT_INITIALIZED };
    // SAFETY: as the caller of the table's function guarantees.
    unsafe { (own.host_register)(ptr, len, flags & !CU_MEMHOSTREGISTER_READ_ONLY) }
}

pub(crate) unsafe extern "C" fn memcpy_async(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    len: usize,
    stream: CUstream,
) -> CUresult {
    let Some(own) = OWN.get() else { return NOT_INITIALIZED };
    // SAFETY: as the caller of the table's function guarantees.
    unsafe { (own.memcpy_async)(dst, src, len, MEMCPY_DEFAULT, stream) }
}

pub(crate) unsafe extern "C" fn memcpy_peer_async(
    dst: CUdeviceptr,
    dst_context: CUcontext,
    src: CUdeviceptr,
    src_context: CUcontext,
    len: usize,
    stream: CUstream,
) -> CUresult {
    let (Some(own), Some(to), Some(from)) =
        (OWN.get(), device_of(dst_context), device_of(src_context))
    else {
        return INVALID_DEVICE;
    };
    // SAFETY: as the caller of the table's function guarantees.
    unsafe { (own.memcpy_peer_async)(dst, to, src, from, len, stream) }
}

/// AMD's cards have no tensor copies: no kernel of theirs asks for a map.
pub(crate) unsafe extern "C" fn tensor_map_encode_tiled(
    _: *mut CUtensorMap,
    _: c_int,
    _: c_uint,
    _: *mut c_void,
    _: *const u64,
    _: *const u64,
    _: *const c_uint,
    _: *const c_uint,
    _: c_int,
    _: c_int,
    _: c_int,
    _: c_int,
) -> CUresult {
    NOT_INITIALIZED
}

pub(crate) unsafe extern "C" fn graph_exec_update(
    exec: CUgraphExec,
    graph: CUgraph,
    info: *mut CUgraphExecUpdateResultInfo,
) -> CUresult {
    let Some(own) = OWN.get() else { return NOT_INITIALIZED };
    let mut node: CUgraphNode = std::ptr::null_mut();
    let mut result: c_int = 0;
    // SAFETY: the pointers are valid for the writes; the handles are the caller's.
    let code = unsafe { (own.graph_exec_update)(exec, graph, &mut node, &mut result) };
    // SAFETY: the caller's pointer is valid for the struct.
    unsafe {
        info.write(CUgraphExecUpdateResultInfo {
            result,
            error_node: node,
            error_from_node: std::ptr::null_mut(),
        });
    }
    code
}

/// The target of device `device` ([`Gfx`]), as the runtime names it.
pub(crate) fn gfx(device: CUdevice) -> Result<Option<Gfx>, CUresult> {
    let Some(own) = OWN.get() else { return Err(NOT_INITIALIZED) };
    let mut properties = [0u64; PROPERTIES_BYTES / 8];
    // SAFETY: the buffer has the struct's size and alignment.
    let code = unsafe { (own.get_properties)(properties.as_mut_ptr().cast(), device) };
    if code != CUDA_SUCCESS {
        return Err(code);
    }
    // SAFETY: the name lies within the buffer, whose every byte is initialised.
    let name = unsafe {
        std::slice::from_raw_parts(
            properties.as_ptr().cast::<c_char>().add(ARCH_NAME_AT).cast::<u8>(),
            ARCH_NAME_BYTES,
        )
    };
    let end = name.iter().position(|byte| *byte == 0).unwrap_or(name.len());
    Ok(Gfx::parse(&String::from_utf8_lossy(&name[..end])))
}

/// The target of an AMD card, for which its machine code is built: `gfx1201` as 0x1201.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gfx(pub u32);

impl Gfx {
    /// The target `name` names: `gfx1201`, or `gfx90a:sramecc+:xnack-` with its features.
    pub fn parse(name: &str) -> Option<Self> {
        let digits = name.strip_prefix("gfx")?.split(':').next()?;
        u32::from_str_radix(digits, 16).ok().map(Self)
    }

    /// The generic target whose machine code this card runs, where the kernels are written for
    /// its generation (LLVM's AMDGPU usage guide, "Generic processor code objects").
    pub fn generic(self) -> Option<&'static str> {
        match self.0 {
            0x1030..=0x1036 => Some("gfx10-3-generic"),
            0x1100..=0x1103 | 0x1150..=0x1153 => Some("gfx11-generic"),
            0x1200..=0x1201 => Some("gfx12-generic"),
            _ => None,
        }
    }

    /// Whether the target is of GPUs in a processor, whose memory is the system's. No card has
    /// one of these.
    pub fn is_integrated(self) -> bool {
        // Vega's first: the engine has no kernels for them, but one beside a card is no card.
        matches!(self.0, 0x902 | 0x909 | 0x90c)
            || matches!(self.0, 0x1033 | 0x1035..=0x1037 | 0x1103 | 0x1150..=0x1153)
    }

    /// Whether machine code of one of the targets `built` runs on this card: its own or its
    /// generation's generic one.
    pub fn runs(self, built: &[&str]) -> bool {
        let own = self.to_string();
        built.iter().any(|target| *target == own || Some(*target) == self.generic())
    }

    /// The generation in words, "RDNA 4 (gfx1201, RX 9070)".
    pub fn class_name(self) -> String {
        let (generation, cards) = match self.0 {
            0x1030..=0x1036 if self.is_integrated() => ("RDNA 2", ", integrated"),
            0x1030..=0x1036 => ("RDNA 2", ", RX 6000"),
            0x1103 => ("RDNA 3", ", integrated"),
            0x1100..=0x1102 => ("RDNA 3", ", RX 7000"),
            0x1150..=0x1153 => ("RDNA 3.5", ", integrated"),
            0x1200 => ("RDNA 4", ", RX 9060"),
            0x1201 => ("RDNA 4", ", RX 9070"),
            _ => return self.to_string(),
        };
        format!("{generation} ({self}{cards})")
    }
}

impl fmt::Display for Gfx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gfx{:x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_is_read_from_the_runtimes_name() {
        assert_eq!(Gfx::parse("gfx1201"), Some(Gfx(0x1201)));
        assert_eq!(Gfx::parse("gfx90a:sramecc+:xnack-"), Some(Gfx(0x90a)));
        assert_eq!(Gfx::parse("gfx1201").unwrap().to_string(), "gfx1201");
        for not in ["", "gfx", "amdgcn", "gfx12-generic"] {
            assert_eq!(Gfx::parse(not), None, "{not}");
        }
    }

    #[test]
    fn a_card_runs_its_own_code_and_its_generations() {
        let card = Gfx(0x1201);
        assert!(card.runs(&["gfx1100", "gfx1201"]));
        assert!(card.runs(&["gfx11-generic", "gfx12-generic"]));
        assert!(!card.runs(&["gfx1200", "gfx11-generic"]));
        assert!(!card.runs(&[]));
        assert!(Gfx(0x1151).runs(&["gfx11-generic"]));
        // An Instinct card or RDNA 1: the kernels are not written for them.
        assert!(!Gfx(0x942).runs(&["gfx10-3-generic", "gfx11-generic", "gfx12-generic"]));
        assert!(!Gfx(0x1010).runs(&["gfx10-3-generic"]));
    }

    #[test]
    fn the_gpus_of_processors_are_told_from_cards() {
        for (gfx, integrated) in [(0x1036, true), (0x1151, true), (0x1103, true)] {
            assert_eq!(Gfx(gfx).is_integrated(), integrated, "{gfx:x}");
            assert!(Gfx(gfx).class_name().ends_with(", integrated)"), "{gfx:x}");
        }
        assert!(
            [0x902, 0x909, 0x90c].iter().all(|g| Gfx(*g).is_integrated()),
            "Ryzen 2000 to 5000"
        );
        for card in [0x906, 0x1010, 0x1030, 0x1032, 0x1100, 0x1102, 0x1200, 0x1201] {
            assert!(!Gfx(card).is_integrated(), "{card:x}");
        }
    }

    #[test]
    fn a_context_is_a_device_and_never_null() {
        for device in [0, 1, 7] {
            assert!(!context_of(device).is_null());
            assert_eq!(device_of(context_of(device)), Some(device));
        }
        assert_eq!(device_of(std::ptr::null_mut()), None);
    }

    #[test]
    fn the_version_of_the_runtime_is_two_numbers() {
        assert_eq!(major_minor(71_725_222), (7, 17));
        assert_eq!(major_minor(60_342_134), (6, 3));
    }
}
