//! Loading and initialising the driver, once per process: NVIDIA's or AMD's ([`Vendor`]).

use std::ffi::{CStr, c_char, c_int};
use std::sync::OnceLock;

use libloading::Library;

use crate::calls::{self, Call};
use crate::error::{Error, Result};
use crate::hip;
use crate::sys::{Api, CONTEXT_FATAL_ERRORS, CUDA_SUCCESS, CUresult, hip_call};

pub(crate) struct Driver {
    pub(crate) api: Api,
    version: (u32, u32),
    vendor: Vendor,
}

/// Whose cards the process drives through this crate.
///
/// One vendor a process: memory, events and peer access of the two do not mix. A machine with
/// cards of both runs a process for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    /// NVIDIA's cards, through the CUDA driver.
    Nvidia,
    /// AMD's cards, through the HIP runtime of ROCm.
    Amd,
}

impl Vendor {
    /// The environment variable that names the vendor's library to load instead of the
    /// system's.
    pub fn library_env(self) -> &'static str {
        match self {
            Vendor::Nvidia => LIBRARY_ENV,
            Vendor::Amd => "ARES_LIBHIP",
        }
    }

    /// The system's library of the vendor.
    fn library(self) -> &'static str {
        match self {
            Vendor::Nvidia => "libcuda.so.1",
            Vendor::Amd => "libamdhip64.so.7",
        }
    }

    /// The library to load: the one the environment names, or the system's.
    fn library_path(self) -> std::ffi::OsString {
        std::env::var_os(self.library_env()).unwrap_or_else(|| self.library().into())
    }

    /// Where ROCm puts its library when the system's linker does not know its directory.
    const ROCM_LIBRARY: &str = "/opt/rocm/lib/libamdhip64.so.7";
}

impl std::fmt::Display for Vendor {
    /// The driver's name in a message.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Vendor::Nvidia => "CUDA",
            Vendor::Amd => "HIP",
        })
    }
}

/// The environment variable that names the CUDA driver library to load instead of
/// the system's `libcuda.so.1`. HIP's is [`Vendor::library_env`].
pub const LIBRARY_ENV: &str = "ARES_LIBCUDA";

/// The oldest CUDA version, as `(major, minor)`, a driver must implement to run this build: the
/// major version of the toolkit that built the kernels (machine code of toolkit 13.x runs on
/// every 13.x driver), and no older than the API this crate binds (`cuda.h` of CUDA 13). See
/// `build.rs`.
pub const DRIVER_NEEDED: (u32, u32) = (include!(concat!(env!("OUT_DIR"), "/driver_needed.rs")), 0);

/// The drivers, NVIDIA's and AMD's: each loaded when it is first asked.
static DRIVERS: [OnceLock<std::result::Result<Driver, Error>>; 2] =
    [OnceLock::new(), OnceLock::new()];

static VENDOR: OnceLock<Vendor> = OnceLock::new();

/// Says whose cards this process drives, before anything asks the driver. Returns false when
/// the process already drives the other vendor's.
pub fn choose_vendor(vendor: Vendor) -> bool {
    *VENDOR.get_or_init(|| vendor) == vendor
}

/// Whose cards this process drives: what [`choose_vendor`] said, or, when nobody chose, NVIDIA's.
/// AMD's only where this build has kernels for them and there is a HIP library but no CUDA one.
pub fn vendor() -> Vendor {
    *VENDOR.get_or_init(|| {
        if crate::BUILT_GFX.is_empty() {
            return Vendor::Nvidia;
        }
        let there = |vendor| open(vendor).is_ok();
        if !there(Vendor::Nvidia) && there(Vendor::Amd) { Vendor::Amd } else { Vendor::Nvidia }
    })
}

/// Whose cards this process drives, where that has been decided.
pub fn chosen_vendor() -> Option<Vendor> {
    VENDOR.get().copied()
}

/// The vendor for a message: what the process drives, without deciding it.
pub(crate) fn vendor_named() -> Vendor {
    chosen_vendor().unwrap_or(Vendor::Nvidia)
}

/// Opens the vendor's library.
fn open(vendor: Vendor) -> Result<Library> {
    // A driver build with extra capabilities (peer-to-peer access between
    // consumer cards needs a patched library next to patched kernel
    // modules) is selected by path; the default is the system's library.
    let path = vendor.library_path();
    // SAFETY: loading libcuda or libamdhip64 runs its initialisers, which have no
    // preconditions on the calling process.
    let load = |path: &std::ffi::OsStr| unsafe { Library::new(path) };
    let named = std::env::var_os(vendor.library_env()).is_some();
    let library = match load(&path) {
        Err(_) if vendor == Vendor::Amd && !named => {
            load(Vendor::ROCM_LIBRARY.as_ref()).or_else(|_| load(&path))
        }
        opened => opened,
    };
    library.map_err(|e| Error::LibraryNotFound(vendor, format!("{}: {e}", path.to_string_lossy())))
}

/// The process-wide driver, loaded and initialised on first use. Every later
/// call returns the same outcome, including the same error.
pub(crate) fn driver() -> Result<&'static Driver> {
    driver_of(vendor())
}

/// The driver of `vendor`, to be asked what it reports. It does not decide whose cards the
/// process drives ([`choose_vendor`]): only [`driver`] opens a device.
pub(crate) fn driver_of(vendor: Vendor) -> Result<&'static Driver> {
    let place = match vendor {
        Vendor::Nvidia => &DRIVERS[0],
        Vendor::Amd => &DRIVERS[1],
    };
    place.get_or_init(|| Driver::load(vendor)).as_ref().map_err(Clone::clone)
}

impl Driver {
    fn load(vendor: Vendor) -> Result<Self> {
        let library = open(vendor)?;
        // The version first, before the other symbols are bound: an older driver may lack some
        // of them, and its version says plainly why it cannot run this build.
        // SAFETY: the library was found under the driver's soname, whose cuDriverGetVersion
        // (hipRuntimeGetVersion) takes a pointer to one int and may be called before cuInit.
        let reported = unsafe { version_of(&library, vendor) }?;
        let version = match vendor {
            Vendor::Nvidia => major_minor(reported),
            Vendor::Amd => hip::major_minor(reported),
        };
        check_version(vendor, version)?;
        // SAFETY: the library was found under the driver's soname. The table keeps it loaded, and
        // the driver is never dropped.
        let api = unsafe {
            match vendor {
                Vendor::Nvidia => Api::bind(library),
                Vendor::Amd => hip::bind(&library).and_then(|()| Api::bind_hip(library)),
            }
        }
        .map_err(|symbol| Error::MissingSymbol(vendor, symbol))?;
        let driver = Driver { api, version, vendor };
        // SAFETY: cuInit takes flags, which must be 0.
        driver.check("cuInit", unsafe { (driver.api.init)(0) })?;
        Ok(driver)
    }

    /// The version of CUDA (of HIP) the driver implements, as `(major, minor)`.
    pub(crate) fn version(&self) -> (u32, u32) {
        self.version
    }

    pub(crate) fn vendor(&self) -> Vendor {
        self.vendor
    }

    /// Counts `call` for the step profile where the driver is HIP ([`crate::count_hip_calls`]).
    pub(crate) fn count(&self, call: impl FnOnce() -> Call) {
        if self.vendor == Vendor::Amd && calls::counting() {
            calls::add(call());
        }
    }

    /// Turns a driver return code into a result that names the call.
    pub(crate) fn check(&self, call: &'static str, code: CUresult) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let text = |f: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult| {
            let mut ptr: *const c_char = std::ptr::null();
            // SAFETY: the driver writes a pointer to a static string, or
            // leaves it null and returns an error for an unknown code.
            let ok = unsafe { f(code, &mut ptr) } == CUDA_SUCCESS && !ptr.is_null();
            if ok {
                // SAFETY: on success the pointer is a NUL-terminated static string.
                unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
            } else {
                "unknown error".to_owned()
            }
        };
        let error = Error::Driver {
            call: match self.vendor {
                Vendor::Nvidia => call,
                Vendor::Amd => hip_call(call),
            },
            code,
            name: text(self.api.get_error_name),
            description: text(self.api.get_error_string),
        };
        if CONTEXT_FATAL_ERRORS.contains(&code) {
            let _ = LOST.set(error.to_string());
        }
        Err(error)
    }
}

/// `cuDriverGetVersion` (`hipRuntimeGetVersion`) of `library`, before anything else of it is
/// bound or initialised.
///
/// # Safety
///
/// `library` must be the driver library of `vendor`.
unsafe fn version_of(library: &Library, vendor: Vendor) -> Result<i32> {
    type GetVersion = unsafe extern "C" fn(*mut c_int) -> CUresult;
    let (call, symbol): (_, &[u8]) = match vendor {
        Vendor::Nvidia => ("cuDriverGetVersion", b"cuDriverGetVersion\0"),
        Vendor::Amd => ("hipRuntimeGetVersion", b"hipRuntimeGetVersion\0"),
    };
    // SAFETY: the caller guarantees this is the vendor's library, whose symbol has this
    // signature (cuda.h, hip_runtime_api.h).
    let get = unsafe { library.get::<GetVersion>(symbol) }
        .map_err(|_| Error::MissingSymbol(vendor, call))?;
    let mut version = 0;
    // SAFETY: the pointer is valid for the write of one int; the call needs no cuInit.
    let code = unsafe { get(&mut version) };
    if code != CUDA_SUCCESS {
        // The error's name and text need symbols not bound yet.
        return Err(Error::Driver {
            call,
            code,
            name: String::new(),
            description: "the driver did not say its version".to_owned(),
        });
    }
    Ok(version)
}

/// `(major, minor)` of a version as the driver reports it (`13020` is 13.2).
fn major_minor(version: i32) -> (u32, u32) {
    let v = version.max(0) as u32;
    (v / 1000, v % 1000 / 10)
}

/// [`Error::DriverTooOld`] for a driver older than [`DRIVER_NEEDED`], or a HIP runtime older than
/// the one the crate binds.
fn check_version(vendor: Vendor, found: (u32, u32)) -> Result<()> {
    let needed = driver_needed(vendor);
    if found < needed {
        return Err(Error::DriverTooOld { vendor, found, needed });
    }
    Ok(())
}

/// The oldest version of CUDA (of HIP) a driver of `vendor` may implement, as `(major, minor)`:
/// [`DRIVER_NEEDED`], or HIP 7.
pub fn driver_needed(vendor: Vendor) -> (u32, u32) {
    match vendor {
        Vendor::Nvidia => DRIVER_NEEDED,
        Vendor::Amd => (hip::API_MAJOR, 0),
    }
}

/// The first error of the process that a kernel left in its context for good.
static LOST: OnceLock<String> = OnceLock::new();

/// The first error of the process that a kernel left in its context for good (an illegal address
/// and the like), once there was one. From then on the driver refuses a context of any device in
/// this process: a context that ends and a new one of the same device or another fail the same way
/// (#236, measured with driver 615: `cuDevicePrimaryCtxRetain` after the last release, after
/// `cuDevicePrimaryCtxReset`, and `cuCtxCreate` on the other card), so only a new process can use
/// the devices again.
pub fn devices_lost() -> Option<String> {
    LOST.get().cloned()
}

/// The version of CUDA (of HIP) the driver of `vendor` implements, as `(major, minor)`. Does
/// not decide whose cards the process drives.
pub fn driver_version(vendor: Vendor) -> Result<(u32, u32)> {
    Ok(driver_of(vendor)?.version())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_driver_older_than_the_build_needs_is_named_with_both_versions() {
        let (major, _) = DRIVER_NEEDED;
        assert!(major >= 13, "{DRIVER_NEEDED:?}");
        assert_eq!(major_minor(12_080), (12, 8));
        let as_driver = |major: u32, minor: u32| (major, minor);
        let check_version = |version| check_version(Vendor::Nvidia, version);
        assert!(check_version(as_driver(major, 0)).is_ok());
        assert!(check_version(as_driver(major, 2)).is_ok());
        assert!(check_version(as_driver(major + 1, 0)).is_ok());
        let old = check_version(as_driver(major - 1, 9)).unwrap_err();
        assert!(
            matches!(old, Error::DriverTooOld { found, needed, .. } if found == (major - 1, 9)
                && needed == DRIVER_NEEDED),
            "{old:?}"
        );
        let said = old.to_string();
        assert!(said.contains(&format!("CUDA {}.9", major - 1)), "{said}");
        assert!(said.contains(&format!("{major}.0 or newer")), "{said}");
        // No promise for the GPUs: a newer driver runs only a GPU of a class this build has.
        assert!(!said.contains("through CUDA"), "{said}");
    }

    #[test]
    fn messages_name_the_vendor_whose_driver_failed() {
        let old = check_version(Vendor::Amd, (6, 4)).unwrap_err().to_string();
        assert!(old.contains("the HIP driver implements HIP 6.4") && !old.contains("580"), "{old}");
        let missing = Error::LibraryNotFound(Vendor::Amd, "libamdhip64.so.7: none".to_owned());
        assert!(missing.to_string().starts_with("the HIP driver library could not"), "{missing}");
        assert_eq!(hip_call("cuMemAlloc"), "hipMalloc");
        assert_eq!(hip_call("cuCtxSynchronize"), "hipDeviceSynchronize");
        // One with an adapter: the function it stands for.
        assert_eq!(hip_call("cuMemcpyPeerAsync"), "hipMemcpyPeerAsync");
    }
}
