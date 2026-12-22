//! Loading and initialising the driver, once per process.

use std::ffi::{CStr, c_char, c_int};
use std::sync::OnceLock;

use libloading::Library;

use crate::error::{Error, Result};
use crate::sys::{Api, CONTEXT_FATAL_ERRORS, CUDA_SUCCESS, CUresult};

pub(crate) struct Driver {
    pub(crate) api: Api,
    version: i32,
}

/// The environment variable that names the driver library to load instead of
/// the system's `libcuda.so.1`.
pub const LIBRARY_ENV: &str = "ARES_LIBCUDA";

/// The oldest CUDA version, as `(major, minor)`, a driver must implement to run this build: the
/// major version of the toolkit that built the kernels (machine code of toolkit 13.x runs on
/// every 13.x driver), and no older than the API this crate binds (`cuda.h` of CUDA 13). See
/// `build.rs`.
pub const DRIVER_NEEDED: (u32, u32) = (include!(concat!(env!("OUT_DIR"), "/driver_needed.rs")), 0);

static DRIVER: OnceLock<std::result::Result<Driver, Error>> = OnceLock::new();

/// The process-wide driver, loaded and initialised on first use. Every later
/// call returns the same outcome, including the same error.
pub(crate) fn driver() -> Result<&'static Driver> {
    DRIVER.get_or_init(Driver::load).as_ref().map_err(Clone::clone)
}

impl Driver {
    fn load() -> Result<Self> {
        // A driver build with extra capabilities (peer-to-peer access between
        // consumer cards needs a patched library next to patched kernel
        // modules) is selected by path; the default is the system's library.
        let path = std::env::var_os(LIBRARY_ENV).unwrap_or_else(|| "libcuda.so.1".into());
        // SAFETY: loading libcuda runs its initialisers, which have no
        // preconditions on the calling process.
        let library = unsafe { Library::new(&path) }
            .map_err(|e| Error::LibraryNotFound(format!("{}: {e}", path.to_string_lossy())))?;
        // The version first, before the other symbols are bound: an older driver may lack some
        // of them, and its version says plainly why it cannot run this build.
        // SAFETY: the library was found under the driver's soname, whose cuDriverGetVersion
        // takes a pointer to one int and may be called before cuInit.
        let version = unsafe { version_of(&library) }?;
        check_version(version)?;
        // SAFETY: the library was found under the driver's soname.
        let api = unsafe { Api::bind(library) }.map_err(Error::MissingSymbol)?;
        let driver = Driver { api, version };
        // SAFETY: cuInit takes flags, which must be 0.
        driver.check("cuInit", unsafe { (driver.api.init)(0) })?;
        Ok(driver)
    }

    /// The CUDA version the driver implements, as `(major, minor)`.
    pub(crate) fn version(&self) -> (u32, u32) {
        major_minor(self.version)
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
            call,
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

/// `cuDriverGetVersion` of `library`, before anything else of it is bound or initialised.
///
/// # Safety
///
/// `library` must be the CUDA driver library.
unsafe fn version_of(library: &Library) -> Result<i32> {
    type GetVersion = unsafe extern "C" fn(*mut c_int) -> CUresult;
    // SAFETY: the caller guarantees this is libcuda, whose cuDriverGetVersion has this
    // signature (cuda.h).
    let get = unsafe { library.get::<GetVersion>(b"cuDriverGetVersion\0") }
        .map_err(|_| Error::MissingSymbol("cuDriverGetVersion"))?;
    let mut version = 0;
    // SAFETY: the pointer is valid for the write of one int; the call needs no cuInit.
    let code = unsafe { get(&mut version) };
    if code != CUDA_SUCCESS {
        // The error's name and text need symbols not bound yet.
        return Err(Error::Driver {
            call: "cuDriverGetVersion",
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

/// [`Error::DriverTooOld`] for a driver older than [`DRIVER_NEEDED`].
fn check_version(version: i32) -> Result<()> {
    let found = major_minor(version);
    if found < DRIVER_NEEDED {
        return Err(Error::DriverTooOld { found, needed: DRIVER_NEEDED });
    }
    Ok(())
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

/// The CUDA version the installed driver implements, as `(major, minor)`.
pub fn driver_version() -> Result<(u32, u32)> {
    Ok(driver()?.version())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_driver_older_than_the_build_needs_is_named_with_both_versions() {
        let (major, _) = DRIVER_NEEDED;
        assert!(major >= 13, "{DRIVER_NEEDED:?}");
        let as_driver = |major: u32, minor: u32| (major * 1000 + minor * 10) as i32;
        assert_eq!(major_minor(as_driver(12, 8)), (12, 8));
        assert!(check_version(as_driver(major, 0)).is_ok());
        assert!(check_version(as_driver(major, 2)).is_ok());
        assert!(check_version(as_driver(major + 1, 0)).is_ok());
        let old = check_version(as_driver(major - 1, 9)).unwrap_err();
        assert!(
            matches!(old, Error::DriverTooOld { found, needed } if found == (major - 1, 9)
                && needed == DRIVER_NEEDED),
            "{old:?}"
        );
        let said = old.to_string();
        assert!(said.contains(&format!("CUDA {}.9", major - 1)), "{said}");
        assert!(said.contains(&format!("{major}.0 or newer")), "{said}");
        // No promise for the GPUs: a newer driver runs only a GPU of a class this build has.
        assert!(!said.contains("through CUDA"), "{said}");
    }
}
