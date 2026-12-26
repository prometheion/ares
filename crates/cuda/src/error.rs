use crate::memory::DevicePtr;

/// Why a CUDA operation failed.
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    #[error("the CUDA driver library could not be loaded: {0}")]
    LibraryNotFound(String),
    #[error(
        "the CUDA driver library lacks {0}; the driver is older than this engine supports \
         (CUDA 13.0 or newer is needed)"
    )]
    MissingSymbol(&'static str),
    /// The driver implements an older CUDA than this build needs ([`crate::DRIVER_NEEDED`]).
    /// It says nothing of the GPUs: whether a newer driver runs them depends on their classes,
    /// which this driver is not asked for.
    #[error(
        "the CUDA driver implements CUDA {}.{}, and this build needs {}.{} or newer{}",
        .found.0,
        .found.1,
        .needed.0,
        .needed.1,
        driver_series(.needed.0)
            .map_or(String::new(), |s| format!(" (an NVIDIA driver of the {s} series or newer)"))
    )]
    DriverTooOld { found: (u32, u32), needed: (u32, u32) },
    /// A driver call returned an error code.
    #[error("{call} failed: {name} ({code}): {description}")]
    Driver { call: &'static str, code: i32, name: String, description: String },
    #[error("there is no CUDA device {ordinal} (the driver reports {count})")]
    NoSuchDevice { ordinal: u32, count: u32 },
    /// The device is of a class this build has no machine code for
    /// ([`crate::DeviceInfo::check_class`]); `built` names the classes it has.
    #[error(
        "device {ordinal} ({name}) has compute capability {major}.{minor}, a class this build \
         does not run: CUDA runs only on tested GPU classes, and this build has machine code for \
         {built}. Other GPUs run through the Vulkan backend (--backend vulkan), which runs the \
         dense Qwen3.5 and Qwen3.8 models (qwen35) on one device"
    )]
    UntestedClass { ordinal: u32, name: String, major: u32, minor: u32, built: String },
    #[error("the kernel module has no function '{0}'")]
    NoSuchKernel(String),
    #[error("{what}: {detail}")]
    Invalid { what: &'static str, detail: String },
    /// NVML, the driver's management library, could not be used or refused a
    /// call ([`crate::device_use`]).
    #[error("NVML: {0}")]
    Nvml(String),
    /// A kernel left an error in its context for good earlier in this process, and the driver
    /// refuses every device to the process since ([`crate::devices_lost`]).
    #[error(
        "the CUDA driver refuses every device to this process since a kernel failed ({0}); only \
         a new process can use them"
    )]
    DevicesLost(String),
}

impl Error {
    /// The driver's error code, when the driver reported one.
    pub fn code(&self) -> Option<i32> {
        match self {
            Error::Driver { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// Whether the driver refused an allocation for lack of memory.
    pub fn is_out_of_memory(&self) -> bool {
        self.code() == Some(2)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// The NVIDIA driver series that first implements CUDA `major`, where it is known, for the
/// messages.
fn driver_series(major: u32) -> Option<&'static str> {
    match major {
        13 => Some("580"),
        _ => None,
    }
}

/// The driver of NVIDIA that this build needs, in words ([`crate::DRIVER_NEEDED`]).
pub fn driver_series_needed() -> String {
    let (major, minor) = crate::DRIVER_NEEDED;
    match driver_series(major) {
        Some(series) => format!("the driver of the {series} series or newer"),
        None => format!("a driver that implements CUDA {major}.{minor} or newer"),
    }
}

/// An [`Error::Invalid`] about `what`.
pub(crate) fn invalid(what: &'static str, detail: String) -> Error {
    Error::Invalid { what, detail }
}

/// An [`Error::Invalid`] about `what` unless `ptr` lies on a multiple of `align` bytes.
pub(crate) fn check_align(what: &'static str, ptr: DevicePtr, align: u64) -> Result<()> {
    if !ptr.as_raw().is_multiple_of(align) {
        return Err(invalid(
            what,
            format!("address {:#x} is not aligned to {align} bytes", ptr.as_raw()),
        ));
    }
    Ok(())
}
