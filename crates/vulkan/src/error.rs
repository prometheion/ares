use ares_core::units::Bytes;
use ash::vk;

/// Why a Vulkan operation failed.
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    #[error("the Vulkan loader (libvulkan.so.1) could not be loaded: {0}")]
    LibraryNotFound(String),
    /// A Vulkan call returned an error code.
    #[error("{call} failed: {name} ({code})")]
    Vulkan { call: &'static str, code: i32, name: String },
    #[error("there is no Vulkan device {ordinal} (the loader reports {count} usable)")]
    NoSuchDevice { ordinal: u32, count: u32 },
    /// The device exists but lacks something the engine needs.
    #[error("{device} cannot be used by the engine: {reason}")]
    Unsupported { device: String, reason: String },
    #[error("the kernel module has no function '{0}'")]
    NoSuchKernel(String),
    #[error("{what}: {detail}")]
    Invalid { what: &'static str, detail: String },
    /// A submission failed while the process held more of a heap than the driver allows it
    /// (`submission_error`): on RADV a submission whose memory the kernel cannot make resident
    /// fails as a lost device ("Not enough memory for command submission", #346). Not an
    /// allocation that can be retried smaller, and not a crash of the device.
    #[error("{call} failed ({name}) for want of memory in heap {heap}: {detail}")]
    HeapFull { call: &'static str, name: String, heap: u32, detail: String },
}

/// What one memory heap of a device holds and allows, as the driver reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapState {
    /// The heap's index among the device's heaps.
    pub index: u32,
    /// Its size.
    pub size: u64,
    /// What the driver lets this process hold in it (`VK_EXT_memory_budget`'s budget, which
    /// other processes' use lowers); `None` without the extension.
    pub budget: Option<u64>,
    /// What this process holds in it now by the driver's count; `None` without the extension.
    pub usage: Option<u64>,
    /// Whether it is the device's own memory (`DEVICE_LOCAL`); otherwise host memory the device
    /// reads over the bus (amdgpu's GTT).
    pub device_local: bool,
}

/// The error of a submission (`call`) that failed with `result` while the device's heaps were
/// as `heaps` says. A failure for want of memory, or a lost device, while the process holds
/// more of a host heap (one that is not `DEVICE_LOCAL`, which the engine's page-locked memory
/// fills) than its budget (or, without one, its size) is [`Error::HeapFull`], which names the
/// heap; any other failure is the plain code. A device-local heap past its budget is not put on
/// a heap: the driver moves VRAM out to the host when another program takes it, and a lost
/// device then is no more likely for want of memory than for any other reason, while the plain
/// code keeps the advice on VRAM and the context that an error for want of memory gets.
pub(crate) fn submission_error(
    call: &'static str,
    result: vk::Result,
    heaps: &[HeapState],
) -> Error {
    let memory = matches!(
        result,
        vk::Result::ERROR_DEVICE_LOST
            | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
    );
    let over = |h: &&HeapState| {
        !h.device_local && h.usage.is_some_and(|held| held > h.budget.unwrap_or(h.size))
    };
    match heaps.iter().find(over).filter(|_| memory) {
        Some(h) => Error::HeapFull {
            call,
            name: format!("{result:?}"),
            heap: h.index,
            detail: format!(
                "this process holds {} of it (host memory the device reads over the bus, {}{}), \
                 more than the driver can make resident for a submission; the engine's \
                 page-locked memory (--ram) must stay under it",
                Bytes(h.usage.unwrap_or(0)),
                Bytes(h.size),
                h.budget.map_or(String::new(), |b| format!(", the driver's budget {}", Bytes(b))),
            ),
        },
        None => Error::vk(call, result),
    }
}

impl Error {
    /// The Vulkan result code, when a Vulkan call reported one.
    pub fn code(&self) -> Option<i32> {
        match self {
            Error::Vulkan { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// Whether Vulkan refused an allocation for lack of memory.
    pub fn is_out_of_memory(&self) -> bool {
        matches!(
            self.code(),
            Some(c) if c == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw()
                || c == vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw()
        )
    }

    /// Whether Vulkan refused an allocation because the device has as many live as it allows
    /// (`maxMemoryAllocationCount`), however much memory is left.
    pub fn is_too_many_objects(&self) -> bool {
        self.code() == Some(vk::Result::ERROR_TOO_MANY_OBJECTS.as_raw())
    }

    /// Whether the device was lost (a crash or a reset). Nothing on it can be
    /// used afterwards.
    pub fn is_device_lost(&self) -> bool {
        self.code() == Some(vk::Result::ERROR_DEVICE_LOST.as_raw())
    }

    /// Wraps a result code, naming the call that returned it.
    pub(crate) fn vk(call: &'static str, result: vk::Result) -> Self {
        Error::Vulkan { call, code: result.as_raw(), name: format!("{result:?}") }
    }

    pub(crate) fn invalid(what: &'static str, detail: impl Into<String>) -> Self {
        Error::Invalid { what, detail: detail.into() }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Turns the `Result` of an ash call into one that names the call.
pub(crate) trait Check<T> {
    fn check(self, call: &'static str) -> Result<T>;
}

impl<T> Check<T> for std::result::Result<T, vk::Result> {
    fn check(self, call: &'static str) -> Result<T> {
        self.map_err(|code| Error::vk(call, code))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// The heaps of the tester's RX 9070 XT (#346): GTT 31.35 GiB, of which the process held the
    /// 33.39 GiB tier of experts and more; and the card's 16 GiB.
    fn heaps(gtt_held: u64) -> [HeapState; 2] {
        let gtt = 31.35 * GIB as f64;
        [
            HeapState {
                index: 0,
                size: gtt as u64,
                budget: Some(gtt as u64 - GIB / 4),
                usage: Some(gtt_held),
                device_local: false,
            },
            HeapState {
                index: 1,
                size: 16 * GIB,
                budget: Some(15 * GIB),
                usage: Some(12 * GIB),
                device_local: true,
            },
        ]
    }

    #[test]
    fn a_submission_lost_while_a_heap_is_past_its_budget_names_the_heap() {
        let held = (33.39 * GIB as f64) as u64 + GIB;
        let error = submission_error("vkQueueSubmit", vk::Result::ERROR_DEVICE_LOST, &heaps(held));
        assert!(matches!(error, Error::HeapFull { heap: 0, .. }), "{error}");
        assert!(!error.is_device_lost() && !error.is_out_of_memory());
        let text = error.to_string();
        assert!(
            text.starts_with(
                "vkQueueSubmit failed (ERROR_DEVICE_LOST) for want of memory in heap 0:"
            )
        );
        assert!(text.contains("this process holds 34.39 GiB of it (host memory the device reads over the bus, 31.35 GiB, the driver's budget 31.10 GiB)"), "{text}");
        assert!(text.contains("--ram"), "{text}");
    }

    #[test]
    fn a_submission_lost_under_every_budget_is_the_plain_code() {
        let error =
            submission_error("vkQueueSubmit", vk::Result::ERROR_DEVICE_LOST, &heaps(20 * GIB));
        assert!(error.is_device_lost(), "{error}");
        // VRAM past its budget (another program took VRAM) is not the host heap's, and --ram
        // is not the advice: the plain code, which keeps the advice on VRAM and the context.
        let mut vram = heaps(20 * GIB);
        vram[1].usage = Some(15 * GIB + 1);
        let error = submission_error("vkQueueSubmit", vk::Result::ERROR_DEVICE_LOST, &vram);
        assert!(error.is_device_lost() && !error.to_string().contains("--ram"), "{error}");
        let error =
            submission_error("vkQueueSubmit", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, &vram);
        assert!(error.is_out_of_memory(), "{error}");
        // The count of live allocations is no lack of memory, and is told apart (#438).
        let error = Error::vk("vkAllocateMemory", vk::Result::ERROR_TOO_MANY_OBJECTS);
        assert!(error.is_too_many_objects() && !error.is_out_of_memory(), "{error}");
        assert!(
            !Error::vk("vkAllocateMemory", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                .is_too_many_objects()
        );
        // Another failure is never put on a heap.
        let full = heaps(40 * GIB);
        let error =
            submission_error("vkQueueSubmit", vk::Result::ERROR_INITIALIZATION_FAILED, &full);
        assert!(matches!(error, Error::Vulkan { .. }), "{error}");
        // Without VK_EXT_memory_budget nothing says what the process holds.
        let unknown = full.map(|h| HeapState { usage: None, budget: None, ..h });
        let error = submission_error("vkQueueSubmit", vk::Result::ERROR_DEVICE_LOST, &unknown);
        assert!(error.is_device_lost(), "{error}");
    }
}
