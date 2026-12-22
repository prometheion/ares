//! Devices: describing the hardware, and opening a logical device on it.

use std::collections::BTreeMap;
use std::ffi::c_char;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, Weak};

use ash::vk;

use crate::error::{Check, CheckLost, Error, HeapState, Result};
use crate::fault::FaultReport;
use crate::instance::{
    INTERNALLY_SYNCHRONIZED_QUEUE, INTERNALLY_SYNCHRONIZED_QUEUES, Instance,
    InternallySynchronizedQueues, PUSH_CONSTANT_BYTES, Physical, SHARING_EXTENSIONS, instance,
};
use crate::memory::DevicePtr;
use crate::placement::KernelMemory;
use crate::stream::StreamInner;
use crate::transfer::{Transfer, WORK_STAGES, full_barrier};

/// Where a device sits on the PCI bus. Two devices behind the same host
/// bridge can exchange data directly when the driver allows peer access.
///
/// Unlike the CUDA layer's, this carries the PCI function too, because Vulkan
/// reports it; the CUDA layer always shows `.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

impl fmt::Display for PciAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}:{:02x}:{:02x}.{:x}", self.domain, self.bus, self.device, self.function)
    }
}

/// The kind of a device. Processor-based implementations (llvmpipe, SwiftShader)
/// are never listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceType {
    Discrete,
    Integrated,
    Virtual,
    Other,
}

/// What the loader reports about a device without opening it. Reading this
/// creates no logical device and allocates nothing on the GPU.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Index of the device in [`devices`], and what [`Device::open`] takes.
    /// The loader's order has nothing to do with the CUDA driver's: match
    /// devices of the two layers by `uuid`.
    pub ordinal: u32,
    pub name: String,
    /// PCI vendor id: 0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel.
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: DeviceType,
    /// The highest Vulkan version the device implements, `(major, minor,
    /// patch)`. The engine needs 1.2.
    pub api_version: (u32, u32, u32),
    /// The driver's version number in its vendor's own encoding.
    pub driver_version: u32,
    /// Size in bytes of the device's video memory (the largest device-local
    /// heap). On a GPU that shares system memory it is that memory.
    pub total_memory: u64,
    /// The PCI address, when the device implements `VK_EXT_pci_bus_info`.
    pub pci: Option<PciAddress>,
    /// `VkPhysicalDeviceIDProperties::deviceUUID`. For NVIDIA it is the
    /// UUID that CUDA reports for the same GPU, which is how the engine knows
    /// that a Vulkan device and a CUDA device are one.
    pub uuid: [u8; 16],
    /// `VkPhysicalDeviceIDProperties::deviceLUID`, where the driver says it is valid (Windows).
    pub luid: Option<[u8; 8]>,
    /// The driver, as `VkDriverId` numbers it (`VK_DRIVER_ID_MESA_RADV` is 3); 0 where the
    /// device implements no Vulkan 1.2, which reports it.
    pub driver_id: i32,
    /// Whether shaders read and write 16-bit values in storage buffers
    /// (`storageBuffer16BitAccess`); false below Vulkan 1.2, where the engine does not ask.
    pub storage_16bit: bool,
    /// Invocations per subgroup (warp). The kernels' reductions use subgroup
    /// operations and need at least 8.
    pub subgroup_size: u32,
    /// The matrix products the tensor cores run for a subgroup
    /// (`VK_KHR_cooperative_matrix`, subgroup scope); empty if the device has no such
    /// extension.
    pub cooperative_matrix: Vec<CooperativeMatrix>,
    /// Whether the driver runs the packed 8-bit integer dot products (signed and
    /// signed-by-unsigned) as single hardware instructions
    /// (`VK_KHR_shader_integer_dot_product`'s `integerDotProduct4x8BitPacked*Accelerated`).
    /// The quantized weight kernels use them; without the hardware they would
    /// still give the same results, with four multiplications.
    pub integer_dot_product: bool,
    /// The queue the engine copies on beside its compute queue, where the device has one: a
    /// family of its own that only copies, else the second queue of the compute family
    /// (`None` where the device has neither: everything then runs on the compute queue).
    pub transfer_queue: Option<TransferQueueInfo>,
}

/// Where the engine's copy queue is on a device ([`DeviceInfo::transfer_queue`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferQueueInfo {
    /// The queue family.
    pub family: u32,
    /// The queue's index in the family.
    pub index: u32,
    /// Whether the family is one of its own (it copies and neither computes nor draws: a
    /// hardware copy engine, where the driver has one), not the second queue of the compute
    /// family.
    pub dedicated: bool,
}

/// The element type of a cooperative matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentType {
    F16,
    F32,
    F64,
    Bf16,
    /// 8-bit floats (4 exponent and 3 mantissa bits, and 5 and 2).
    E4M3,
    E5M2,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    /// Anything else: the raw `VkComponentTypeKHR`.
    Other(i32),
}

/// Component types newer than the bindings this crate builds on.
const BFLOAT16: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1_000_141_000);
const FLOAT_E4M3: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1_000_491_002);
const FLOAT_E5M2: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1_000_491_003);

impl ComponentType {
    pub(crate) fn from_raw(raw: vk::ComponentTypeKHR) -> Self {
        match raw {
            vk::ComponentTypeKHR::FLOAT16 => Self::F16,
            vk::ComponentTypeKHR::FLOAT32 => Self::F32,
            vk::ComponentTypeKHR::FLOAT64 => Self::F64,
            BFLOAT16 => Self::Bf16,
            FLOAT_E4M3 => Self::E4M3,
            FLOAT_E5M2 => Self::E5M2,
            vk::ComponentTypeKHR::SINT8 => Self::I8,
            vk::ComponentTypeKHR::SINT16 => Self::I16,
            vk::ComponentTypeKHR::SINT32 => Self::I32,
            vk::ComponentTypeKHR::SINT64 => Self::I64,
            vk::ComponentTypeKHR::UINT8 => Self::U8,
            vk::ComponentTypeKHR::UINT16 => Self::U16,
            vk::ComponentTypeKHR::UINT32 => Self::U32,
            vk::ComponentTypeKHR::UINT64 => Self::U64,
            other => Self::Other(other.as_raw()),
        }
    }
}

/// One shape of matrix product the tensor cores run for a whole subgroup
/// (`VkCooperativeMatrixPropertiesKHR`): `result = a * b + c` with `a` of `m x k`, `b` of
/// `k x n`, `c` and the result of `m x n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CooperativeMatrix {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: ComponentType,
    pub b: ComponentType,
    pub c: ComponentType,
    pub result: ComponentType,
    /// Whether the integer accumulation saturates.
    pub saturating: bool,
}

/// How a thread waits for the device when it synchronises.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Wait {
    /// Poll on a core. Lowest latency; the choice for the threads that drive
    /// a device during inference.
    Spin,
    /// Poll, yielding the core between polls.
    Yield,
    /// Sleep in the driver until the device signals. For threads that wait
    /// rarely.
    #[default]
    Block,
}

/// The number of devices the engine can open: every Vulkan device except
/// processor-based ones.
pub fn device_count() -> Result<u32> {
    Ok(instance()?.physical.len() as u32)
}

/// Describes every device without creating a logical device on any of them.
/// A device the engine cannot use (for lack of a feature) is listed all the
/// same; [`Device::open`] says why it cannot be opened.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    Ok(instance()?.physical.iter().map(|p| p.info.clone()).collect())
}

/// Memory of an opened device right now.
#[derive(Clone, Copy, Debug)]
pub struct MemInfo {
    pub free: u64,
    pub total: u64,
}

/// Whether a device is opened with f16 arithmetic in shaders (`shaderFloat16`): wherever it
/// has the feature. The f16 prefill kernels need it, on cooperative matrices (whose operands are
/// f16: every such device has it) and without them (they decode the weights to f16), and so do
/// the layer kernels that write f16 activations.
fn float16_enabled(physical: &Physical) -> bool {
    physical.shader_float16
}

/// Locks a mutex whose holder panicked. Everything behind the mutexes of this
/// crate is left consistent at every point a panic could occur.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A device's counts of its submissions and host waits since it was opened ([`Device::counts`]),
/// with the host's nanoseconds in each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub submits: u64,
    pub submit_ns: u64,
    /// Of the submissions, the ones to the copy queue, and the host's time in them.
    pub copy_submits: u64,
    pub copy_submit_ns: u64,
    pub host_waits: u64,
    pub host_wait_ns: u64,
}

/// Every device the process opened, while it is open ([`Device::open_devices`]).
static OPEN: Mutex<Vec<Weak<Inner>>> = Mutex::new(Vec::new());

/// `VkVendorId` of NVIDIA.
const VENDOR_NVIDIA: u32 = 0x10de;

/// Which locks the host holds around a submission to a queue, in this order: the device's, then
/// the queue's.
///
/// Ported from llama.cpp (`vk_queue_handle_synchronized::submit` and
/// `vk_queue_handle_unsynchronized::submit` in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` at commit
/// 075e6c75d97b12089026c8cfa78256ae3ba183da, MIT; its queue setup, `ggml_vk_create_queue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LockPolicy {
    /// One lock across every queue of the device. NVIDIA's driver is not safe with submissions
    /// to two queues at once (llama.cpp's workaround for a driver bug; a rule by vendor that the
    /// driver's own version may relax, after a measurement).
    pub(crate) device_wide: bool,
    /// One lock for each queue. A device that implements `VK_KHR_internally_synchronized_queues`
    /// is opened with it, and its queues need none: threads submit to one queue at once.
    pub(crate) per_queue: bool,
}

impl LockPolicy {
    /// The locks of a device of `vendor_id` that opens `queues` queues, with or without the
    /// extension.
    pub(crate) fn of(vendor_id: u32, internally_synchronized: bool, queues: usize) -> Self {
        Self {
            device_wide: vendor_id == VENDOR_NVIDIA && queues >= 2,
            per_queue: !internally_synchronized,
        }
    }

    /// The policy in words, for the log: "no lock", "one lock for each queue", "one lock for the
    /// device (NVIDIA)", and the combination.
    pub(crate) fn describe(self, vendor_id: u32, internally_synchronized: bool) -> String {
        let sync = if internally_synchronized {
            "queues internally synchronized"
        } else {
            "queues not internally synchronized"
        };
        let locks = match (self.device_wide, self.per_queue) {
            (false, false) => "submits without a lock".to_owned(),
            (false, true) => "submits under one lock for each queue".to_owned(),
            (true, false) => format!(
                "submits under one lock for the device ({})",
                if vendor_id == VENDOR_NVIDIA { "NVIDIA" } else { "this driver" }
            ),
            (true, true) => {
                "submits under one lock for the device and one for each queue".to_owned()
            }
        };
        format!("{locks}, {sync}")
    }
}

/// What a queue of a device is for. Kernels always run on the compute queue; the copy queue
/// takes copies and fills only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The queue the kernels run on, which copies too.
    Compute,
    /// The queue beside it that only copies ([`DeviceInfo::transfer_queue`]).
    Transfer,
}

/// What a stream on a queue needs to know of it, copied into the stream when it is made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QueueFacts {
    pub(crate) role: Role,
    /// The queue's family.
    pub(crate) family: u32,
    /// The pipeline stages of the queue's work: the stages a barrier on the queue may name
    /// (the compute queue's kernels and copies, the copy queue's copies only: a barrier that
    /// names a compute stage on a queue that cannot compute is an error).
    pub(crate) stages: vk::PipelineStageFlags,
    /// The accesses the queue's work writes, and the ones its later commands read and write.
    pub(crate) writes: vk::AccessFlags,
    pub(crate) accesses: vk::AccessFlags,
    /// The bits of the queue's timestamps (0: it writes none).
    pub(crate) timestamp_valid_bits: u32,
    /// Whether the queue resets a query pool in a command buffer; if not, the host does.
    pub(crate) resets_queries: bool,
}

impl QueueFacts {
    /// The barrier that makes every earlier write of the queue's work visible to every later
    /// command on it: the compute queue's names kernels and copies, the copy queue's copies.
    pub(crate) fn barrier(&self) -> (vk::PipelineStageFlags, vk::MemoryBarrier<'static>) {
        (
            self.stages,
            vk::MemoryBarrier::default()
                .src_access_mask(self.writes)
                .dst_access_mask(self.accesses),
        )
    }
}

/// A queue of a device, and the lock around its submissions where it needs one.
pub(crate) struct Queue {
    raw: vk::Queue,
    pub(crate) facts: QueueFacts,
    /// Held while a batch is submitted to the queue, when the queue is not internally
    /// synchronized ([`LockPolicy::per_queue`]).
    lock: Option<Mutex<()>>,
}

pub(crate) struct Inner {
    instance: &'static Instance,
    physical: &'static Physical,
    pub(crate) raw: ash::Device,
    /// The queue the kernels run on, and the locks around a submission to it ([`LockPolicy`]).
    queue: Queue,
    /// The queue the copies run on, where the device has one ([`DeviceInfo::transfer_queue`])
    /// and was opened with it ([`Device::transfer_queue`]).
    copy_queue: Option<Queue>,
    /// Where the copy queue is ([`Device::transfer_queue`]).
    copy_info: Option<TransferQueueInfo>,
    /// Why the device was opened without the copy queue it lists ([`Device::copy_queue_failure`]).
    copy_failure: Option<String>,
    /// The queue the copies run on, once chosen ([`Device::choose_copy_queue`]).
    pub(crate) copies: OnceLock<crate::copies::CopyChoice>,
    /// The lock across the device's queues, where the driver needs one ([`LockPolicy`]).
    device_lock: Option<Mutex<()>>,
    wait: Wait,
    /// The layout of every pipeline: push constants only, no descriptor sets.
    pub(crate) layout: vk::PipelineLayout,
    /// Device buffers by start address, so that a raw address can be turned
    /// back into the buffer handle that Vulkan's copy commands need.
    buffers: RwLock<BTreeMap<u64, (vk::Buffer, u64)>>,
    /// The streams opened on this device, to flush them all when the device
    /// is asked to synchronise.
    streams: Mutex<Vec<Weak<StreamInner>>>,
    /// Staging memory and command buffers for the synchronous
    /// `DeviceBuffer::write` and `read`, made on first use.
    pub(crate) transfer: Mutex<Option<Transfer>>,
    /// Bytes of device memory allocated through this crate, for `mem_info`
    /// on a device without `VK_EXT_memory_budget`.
    allocated: AtomicU64,
    /// Taken by a large allocation while it is made (`placement::Watch`).
    pub(crate) large: Mutex<()>,
    /// The compiler statistics of pipelines (`ARES_VK_PIPELINE_STATS`), when asked for.
    pub(crate) pipeline_stats: Option<ash::khr::pipeline_executable_properties::Device>,
    /// File descriptors of memory (`VK_KHR_external_memory_fd`), when the device has them.
    pub(crate) memory_fd: Option<ash::khr::external_memory_fd::Device>,
    /// Imports of host pages (`VK_EXT_external_memory_host`).
    pub(crate) host_memory: Option<ash::ext::external_memory_host::Device>,
    /// File descriptors of semaphores (`VK_KHR_external_semaphore_fd`).
    pub(crate) semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
    /// The driver's report of a device's faults (`VK_EXT_device_fault`), where the device is
    /// opened with it ([`Physical::device_fault`]).
    fault: Option<ash::ext::device_fault::Device>,
    /// What the driver reported when the device was first found lost ([`Device::lost_report`]).
    lost: OnceLock<FaultReport>,
    /// Whether streams made from now on take a profile of their commands
    /// ([`Device::profile_streams`]).
    profiled: AtomicBool,
    /// Submissions to the queues and the nanoseconds the host spent in them, host waits for a
    /// timeline and the nanoseconds they took.
    submits: AtomicU64,
    submit_ns: AtomicU64,
    copy_submits: AtomicU64,
    copy_submit_ns: AtomicU64,
    host_waits: AtomicU64,
    host_wait_ns: AtomicU64,
    /// Pipelines made for the device and the nanoseconds the driver took to make them.
    pipelines: AtomicU64,
    pipeline_ns: AtomicU64,
    /// The pipelines that took the driver longest to make, the slowest first
    /// ([`SLOWEST_PIPELINES`] at most).
    slowest: Mutex<Vec<(Arc<str>, std::time::Duration)>>,
}

/// How long the copy queue has to finish its first (empty) submission when the device opens.
const COPY_QUEUE_CHECK: std::time::Duration = std::time::Duration::from_secs(5);

/// What went wrong with a copy queue's first submission.
#[derive(Debug)]
struct CopyQueueFailure {
    why: String,
    /// The queue never answered: the device may never be idle.
    hung: bool,
}

/// How many of the slowest pipelines a device keeps the names of ([`Device::slowest_pipelines`]).
const SLOWEST_PIPELINES: usize = 3;

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: this is the last owner of the device. Every buffer, stream,
        // event and pipeline holds a `Device`, so none is left, and the wait
        // makes sure nothing still runs before the objects below are
        // destroyed.
        unsafe {
            let _ = self.raw.device_wait_idle();
            if let Some(transfer) =
                self.transfer.get_mut().unwrap_or_else(PoisonError::into_inner).take()
            {
                transfer.destroy(&self.raw);
            }
            self.raw.destroy_pipeline_layout(self.layout, None);
            self.raw.destroy_device(None);
        }
    }
}

/// An opened device: a logical device with a compute queue and, where the device has one, a
/// queue beside it that copies (see the `stream` module for how work is ordered between them),
/// shared by clones of this handle.
///
/// Opening a device creates no allocation of note (a few MiB of driver state,
/// where CUDA's context takes a few hundred); buffers, streams and pipelines
/// keep it alive until the last of them is dropped.
#[derive(Clone)]
pub struct Device(pub(crate) Arc<Inner>);

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Device({}: {})", self.0.physical.info.ordinal, self.0.physical.info.name)
    }
}

impl Device {
    /// Opens device `ordinal` (an index into [`devices`]); threads block in
    /// the driver while they wait for it.
    pub fn open(ordinal: u32) -> Result<Self> {
        Self::open_with(ordinal, Wait::default())
    }

    /// Opens device `ordinal`. `wait` chooses how threads wait for it.
    ///
    /// The device gets its copy queue where it lists one, and the queue takes one empty
    /// submission before the device is handed out. A queue that fails it, or does not answer in
    /// [`COPY_QUEUE_CHECK`], is given up: the device is opened again without it, as main opens
    /// it, and [`Device::copy_queue_failure`] says why (a driver that lists a queue it cannot
    /// run must not keep the whole device from serving). `ARES_TEST_VULKAN_COPIES=none` opens
    /// it without the queue at once.
    pub fn open_with(ordinal: u32, wait: Wait) -> Result<Self> {
        let with_queue = crate::copies::copy_queue_switch()? != Some(crate::CopySwitch::Off);
        Self::open_checked(ordinal, wait, with_queue, &|device| {
            device.check_copy_queue(COPY_QUEUE_CHECK)
        })
    }

    /// [`Device::open_with`] with the copy queue's first submission as `check`, so that a test
    /// can make it fail.
    fn open_checked(
        ordinal: u32,
        wait: Wait,
        with_queue: bool,
        check: &dyn Fn(&Device) -> std::result::Result<(), CopyQueueFailure>,
    ) -> Result<Self> {
        let instance = instance()?;
        let physical = instance
            .physical
            .get(ordinal as usize)
            .ok_or(Error::NoSuchDevice { ordinal, count: instance.physical.len() as u32 })?;
        if let Some(reason) = &physical.unusable {
            return Err(Error::Unsupported {
                device: physical.info.name.clone(),
                reason: reason.clone(),
            });
        }
        let wanted = physical.info.transfer_queue.filter(|_| with_queue);
        let device = Self::open_queues(instance, physical, wait, wanted, None)?;
        let failure = wanted.and_then(|_| check(&device).err());
        let device = match failure {
            None => device,
            Some(failure) => {
                if failure.hung {
                    // The device may never be idle, and dropping it waits for that: it stays,
                    // unused, for the life of the process.
                    std::mem::forget(device);
                } else {
                    drop(device);
                }
                Self::open_queues(instance, physical, wait, None, Some(failure.why))?
            }
        };
        let mut open = lock(&OPEN);
        open.retain(|d| d.strong_count() > 0);
        open.push(Arc::downgrade(&device.0));
        Ok(device)
    }

    /// Opens the logical device with its compute queue and `transfer` as the copy queue (`None`:
    /// no copy queue, because the device has none or it was given up for `failure`).
    fn open_queues(
        instance: &'static Instance,
        physical: &'static Physical,
        wait: Wait,
        transfer: Option<TransferQueueInfo>,
        failure: Option<String>,
    ) -> Result<Self> {
        // One queue: the engine's streams are command buffers that are
        // submitted to it in order (see the `stream` module).
        //
        // A device that implements internally synchronized queues makes its queues with the
        // flag, and fetches them with it (`vkGetDeviceQueue2`): the host then needs no lock
        // around a submission.
        let sync = physical.internally_synchronized;
        let queue_flags =
            if sync { INTERNALLY_SYNCHRONIZED_QUEUE } else { vk::DeviceQueueCreateFlags::empty() };
        //
        // The compute queue, and beside it the copy queue where the device has one: a queue of
        // a family of its own, or the second queue of the compute family.
        let priorities = [1.0f32, 1.0];
        let queue_infos: Vec<vk::DeviceQueueCreateInfo> = match transfer {
            Some(t) if t.dedicated => vec![
                vk::DeviceQueueCreateInfo::default()
                    .flags(queue_flags)
                    .queue_family_index(physical.queue_family)
                    .queue_priorities(&priorities[..1]),
                vk::DeviceQueueCreateInfo::default()
                    .flags(queue_flags)
                    .queue_family_index(t.family)
                    .queue_priorities(&priorities[1..]),
            ],
            Some(_) => vec![
                vk::DeviceQueueCreateInfo::default()
                    .flags(queue_flags)
                    .queue_family_index(physical.queue_family)
                    .queue_priorities(&priorities),
            ],
            None => vec![
                vk::DeviceQueueCreateInfo::default()
                    .flags(queue_flags)
                    .queue_family_index(physical.queue_family)
                    .queue_priorities(&priorities[..1]),
            ],
        };
        // The quantized weight kernels' needs are switched on where the device has
        // them; a device without them still runs everything else.
        let quantized = physical.quantized_unsupported.is_none();
        let cooperative = !physical.info.cooperative_matrix.is_empty();
        let mut v11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(quantized);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .shader_int8(quantized)
            .storage_buffer8_bit_access(quantized)
            // Cooperative matrices are used under the Vulkan memory model, with f16 operands.
            .vulkan_memory_model(quantized || cooperative)
            .shader_float16(float16_enabled(physical))
            // A copy queue that cannot reset a query pool in a command buffer has its
            // timestamps reset by the host.
            .host_query_reset(physical.host_query_reset);
        let mut dot_features = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .features(
                vk::PhysicalDeviceFeatures::default()
                    .shader_int64(true)
                    .shader_int16(quantized)
                    .shader_float64(physical.shader_float64),
            )
            .push_next(&mut v11)
            .push_next(&mut v12);
        let mut extensions: Vec<*const c_char> = if physical.memory_budget {
            vec![ash::ext::memory_budget::NAME.as_ptr()]
        } else {
            vec![]
        };
        if quantized {
            extensions.push(ash::khr::shader_integer_dot_product::NAME.as_ptr());
            features = features.push_next(&mut dot_features);
        }
        let mut coop_features =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        if !physical.info.cooperative_matrix.is_empty() {
            extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            features = features.push_next(&mut coop_features);
        }
        // What the driver knows of a lost device (`Device::lost_report`), where it lists it.
        let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if physical.device_fault {
            extensions.push(ash::ext::device_fault::NAME.as_ptr());
            features = features.push_next(&mut fault_features);
        }
        // A subgroup width of the engine's own, where the kernels need one required
        // (`Physical::required_subgroup`) or the tile kernels need 32 (`Physical::runs_32`).
        // The extension is enabled whenever it is used: the instance is made for Vulkan 1.2,
        // where it is not core (`Physical` uses it only where it is listed).
        let mut size_features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(physical.full_subgroups);
        if physical.required_subgroup.is_some() || (physical.runs_32 && physical.tiles_require_32())
        {
            extensions.push(ash::ext::subgroup_size_control::NAME.as_ptr());
            features = features.push_next(&mut size_features);
        }
        // The compiler's statistics of a pipeline (registers, instructions), when asked
        // for with `ARES_VK_PIPELINE_STATS` and the driver has them.
        let mut executable_features =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);
        let pipeline_stats = std::env::var_os("ARES_VK_PIPELINE_STATS").is_some()
            && physical.extensions.iter().any(|e| {
                e.as_str() == ash::khr::pipeline_executable_properties::NAME.to_str().unwrap_or("")
            });
        if pipeline_stats {
            extensions.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
            features = features.push_next(&mut executable_features);
        }
        let mut sync_features = InternallySynchronizedQueues::new(true);
        if sync {
            extensions.push(INTERNALLY_SYNCHRONIZED_QUEUES.as_ptr());
            features = features.push_next(&mut sync_features);
        }
        // What lets this device share memory and semaphores with another one.
        let listed = |name: &std::ffi::CStr| {
            physical.extensions.iter().any(|e| e.as_bytes() == name.to_bytes())
        };
        for name in SHARING_EXTENSIONS.iter().filter(|name| listed(name)) {
            extensions.push(name.as_ptr());
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&extensions)
            .push_next(&mut features);
        // SAFETY: the physical device belongs to the live instance, and every
        // feature and extension requested was checked when it was described.
        let raw = unsafe { instance.raw.create_device(physical.raw, &info, None) }
            .check("vkCreateDevice")?;

        let range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_CONSTANT_BYTES)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
        // SAFETY: the device was created just above.
        let layout = match unsafe { raw.create_pipeline_layout(&layout_info, None) } {
            Ok(layout) => layout,
            Err(code) => {
                // SAFETY: nothing was created on the device yet.
                unsafe { raw.destroy_device(None) };
                return Err(Error::vk("vkCreatePipelineLayout", code));
            }
        };
        let fetch = |family: u32, index: u32| {
            let info = vk::DeviceQueueInfo2::default()
                .flags(queue_flags)
                .queue_family_index(family)
                .queue_index(index);
            // SAFETY: the family was requested with this index and these flags just above.
            unsafe { raw.get_device_queue2(&info) }
        };
        let queue_count = 1 + usize::from(transfer.is_some());
        let locks = LockPolicy::of(physical.info.vendor_id, sync, queue_count);
        let make = |facts: QueueFacts, index: u32| Queue {
            raw: fetch(facts.family, index),
            facts,
            lock: locks.per_queue.then(|| Mutex::new(())),
        };
        let queue = make(
            QueueFacts {
                role: Role::Compute,
                family: physical.queue_family,
                stages: WORK_STAGES,
                writes: full_barrier().src_access_mask,
                accesses: full_barrier().dst_access_mask,
                timestamp_valid_bits: physical.timestamp_valid_bits,
                resets_queries: true,
            },
            0,
        );
        // The copy queue's work is copies and fills: their stage and their accesses only.
        let transfer_queue = transfer.map(|t| {
            make(
                QueueFacts {
                    role: Role::Transfer,
                    family: t.family,
                    stages: vk::PipelineStageFlags::TRANSFER,
                    writes: vk::AccessFlags::TRANSFER_WRITE,
                    accesses: vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    timestamp_valid_bits: physical.transfer_timestamp_bits,
                    resets_queries: physical.transfer_resets_queries,
                },
                t.index,
            )
        });
        let pipeline_stats = pipeline_stats
            .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance.raw, &raw));
        let memory_fd = listed(ash::khr::external_memory_fd::NAME)
            .then(|| ash::khr::external_memory_fd::Device::new(&instance.raw, &raw));
        let host_memory = listed(ash::ext::external_memory_host::NAME)
            .then(|| ash::ext::external_memory_host::Device::new(&instance.raw, &raw));
        let semaphore_fd = listed(ash::khr::external_semaphore_fd::NAME)
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance.raw, &raw));
        let fault =
            physical.device_fault.then(|| ash::ext::device_fault::Device::new(&instance.raw, &raw));

        let device = Self(Arc::new(Inner {
            instance,
            physical,
            raw,
            queue,
            copy_queue: transfer_queue,
            copy_info: transfer,
            copy_failure: failure,
            copies: OnceLock::new(),
            device_lock: locks.device_wide.then(|| Mutex::new(())),
            wait,
            layout,
            buffers: RwLock::new(BTreeMap::new()),
            streams: Mutex::new(Vec::new()),
            transfer: Mutex::new(None),
            allocated: AtomicU64::new(0),
            large: Mutex::new(()),
            pipeline_stats,
            memory_fd,
            host_memory,
            semaphore_fd,
            fault,
            lost: OnceLock::new(),
            profiled: AtomicBool::new(false),
            submits: AtomicU64::new(0),
            submit_ns: AtomicU64::new(0),
            copy_submits: AtomicU64::new(0),
            copy_submit_ns: AtomicU64::new(0),
            host_waits: AtomicU64::new(0),
            host_wait_ns: AtomicU64::new(0),
            pipelines: AtomicU64::new(0),
            pipeline_ns: AtomicU64::new(0),
            slowest: Mutex::new(Vec::new()),
        }));
        Ok(device)
    }

    /// Submits an empty batch to the copy queue, where the device has one, and waits for it for
    /// `limit`: a driver that lists a queue it cannot run is found now and by name, not by a
    /// hang in the first copy.
    fn check_copy_queue(
        &self,
        limit: std::time::Duration,
    ) -> std::result::Result<(), CopyQueueFailure> {
        if self.0.copy_queue.is_none() {
            return Ok(());
        }
        let broken = |error: Error| CopyQueueFailure {
            why: format!("its first submission failed: {error}"),
            hung: false,
        };
        let raw = self.raw();
        // SAFETY: the device is alive.
        let fence = unsafe { raw.create_fence(&vk::FenceCreateInfo::default(), None) }
            .check("vkCreateFence")
            .map_err(broken)?;
        if let Err(error) = self.submit(Role::Transfer, &[], &[], &[], fence) {
            // SAFETY: the submission failed: nothing waits on the fence.
            unsafe { raw.destroy_fence(fence, None) };
            return Err(broken(error));
        }
        let nanoseconds = u64::try_from(limit.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: the fence was submitted just above and is alive.
        match unsafe { raw.wait_for_fences(&[fence], true, nanoseconds) } {
            Ok(()) => {
                // SAFETY: the fence has signalled: nothing waits on it.
                unsafe { raw.destroy_fence(fence, None) };
                Ok(())
            }
            // The fence stays: the submission may still be pending on it.
            Err(vk::Result::TIMEOUT) => Err(CopyQueueFailure {
                why: format!("it did not finish an empty submission in {} s", limit.as_secs_f32()),
                hung: true,
            }),
            Err(code) => {
                // SAFETY: as above: the wait failed, and the device is lost or out of memory.
                unsafe { raw.destroy_fence(fence, None) };
                Err(broken(Error::vk("vkWaitForFences", code)))
            }
        }
    }

    /// The copy queue the device was opened with ([`DeviceInfo::transfer_queue`] where the
    /// device has one): `None` where it has none, it was turned off
    /// (`ARES_TEST_VULKAN_COPIES=none`), or it was given up ([`Device::copy_queue_failure`]).
    pub fn transfer_queue(&self) -> Option<TransferQueueInfo> {
        self.0.copy_info
    }

    /// Why the device was opened without the copy queue it lists: the queue failed its first
    /// submission, or did not finish it in time.
    pub fn copy_queue_failure(&self) -> Option<&str> {
        self.0.copy_failure.as_deref()
    }

    /// Whether a stream on the copy queue can time events (its family writes timestamps, and
    /// it, or the device, resets a query pool): what the mixture's pricing of an upload needs.
    pub(crate) fn copy_queue_times(&self) -> bool {
        self.0.copy_queue.as_ref().is_some_and(|queue| {
            queue.facts.timestamp_valid_bits > 0
                && (queue.facts.resets_queries || self.0.physical.host_query_reset)
        })
    }

    /// The families a buffer of this device is shared by: the compute family and a family of
    /// the copy queue's own, where the device was opened with one, else `None` (one family
    /// uses every buffer). With `SHARING_MODE_CONCURRENT` over both a buffer needs no hand-over
    /// of ownership between the queues.
    pub(crate) fn sharing_families(&self) -> Option<[u32; 2]> {
        crate::instance::shared_families(self.0.physical.queue_family, self.0.copy_info)
    }

    /// The devices of the process that are open now: page-locked host memory
    /// ([`crate::PinnedBuffer`], [`crate::HostRegistration`]) is imported into each, so
    /// that every one copies from it, as CUDA's portable memory.
    pub(crate) fn open_devices() -> Vec<Device> {
        lock(&OPEN).iter().filter_map(Weak::upgrade).map(Device).collect()
    }

    /// Whether the streams made on this device from now on take a profile of their commands
    /// (`crate::profile`): a timestamp after every barrier and one at the end of every batch,
    /// read by [`crate::Stream::take_profile`]. It costs the device the writes of the timestamps
    /// and the host their reading, so it is off unless asked for. A device whose queue writes no
    /// timestamps is refused (its streams stay unprofiled).
    pub fn profile_streams(&self, on: bool) -> Result<()> {
        if on && self.0.physical.timestamp_valid_bits == 0 {
            return Err(Error::Unsupported {
                device: self.info().name.clone(),
                reason: "its queue does not support timestamps, which a profile needs".into(),
            });
        }
        self.0.profiled.store(on, Ordering::Relaxed);
        Ok(())
    }

    /// Whether streams made now take a profile ([`Device::profile_streams`]).
    pub(crate) fn profiled(&self) -> bool {
        self.0.profiled.load(Ordering::Relaxed)
    }

    /// The pipelines of kernels made for the device since it was opened, and the time the
    /// driver took to make them: on a first start it compiles each, which takes minutes for the
    /// kernels of a model on some drivers; later starts take them from the driver's cache on
    /// disk (#345).
    pub fn pipelines_made(&self) -> (u64, std::time::Duration) {
        let ns = self.0.pipeline_ns.load(Ordering::Relaxed);
        (self.0.pipelines.load(Ordering::Relaxed), std::time::Duration::from_nanos(ns))
    }

    /// The pipelines that took the driver longest to make, with their times, the slowest first.
    pub fn slowest_pipelines(&self) -> Vec<(Arc<str>, std::time::Duration)> {
        lock(&self.0.slowest).clone()
    }

    pub(crate) fn count_pipeline(&self, name: &Arc<str>, took: std::time::Duration) {
        self.0.pipelines.fetch_add(1, Ordering::Relaxed);
        self.0.pipeline_ns.fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
        let mut slowest = lock(&self.0.slowest);
        slowest.push((name.clone(), took));
        slowest.sort_by_key(|(_, took)| std::cmp::Reverse(*took));
        slowest.truncate(SLOWEST_PIPELINES);
    }

    /// The device's submissions to its queue and host waits for a timeline, with the host's
    /// nanoseconds in each, since it was opened.
    pub(crate) fn counts(&self) -> Counts {
        Counts {
            submits: self.0.submits.load(Ordering::Relaxed),
            submit_ns: self.0.submit_ns.load(Ordering::Relaxed),
            copy_submits: self.0.copy_submits.load(Ordering::Relaxed),
            copy_submit_ns: self.0.copy_submit_ns.load(Ordering::Relaxed),
            host_waits: self.0.host_waits.load(Ordering::Relaxed),
            host_wait_ns: self.0.host_wait_ns.load(Ordering::Relaxed),
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.0.physical.info
    }

    /// Whether the device implements `VK_KHR_internally_synchronized_queues` and says its queues
    /// need no lock of the host's (its feature `internallySynchronizedQueues`). Such a device is
    /// opened with the extension, and its submissions take no lock of the queue's.
    pub fn internally_synchronized(&self) -> bool {
        self.0.physical.internally_synchronized
    }

    /// The family of the compute queue and of the copy queue, where the device has one: the same
    /// family where the copy queue is the compute family's second queue.
    pub fn queue_families(&self) -> (u32, Option<u32>) {
        (self.0.queue.facts.family, self.0.copy_queue.as_ref().map(|queue| queue.facts.family))
    }

    /// How submissions to the device's queues are locked, in words, for the log: whether the host
    /// holds a lock for each queue, one for the device (NVIDIA's driver), or none.
    pub fn locks_note(&self) -> String {
        let (device, queue) = (self.0.device_lock.is_some(), self.0.queue.lock.is_some());
        LockPolicy { device_wide: device, per_queue: queue }
            .describe(self.info().vendor_id, self.internally_synchronized())
    }

    pub fn ordinal(&self) -> u32 {
        self.0.physical.info.ordinal
    }

    pub(crate) fn raw(&self) -> &ash::Device {
        &self.0.raw
    }

    pub(crate) fn physical(&self) -> &'static Physical {
        self.0.physical
    }

    /// Whether kernels may compute in f16 (`shaderFloat16`, switched on at open exactly where
    /// [`float16_enabled`] says): the f16 prefill kernels and the fused kernels that write f16
    /// activations need it, and are refused by name without it.
    pub(crate) fn has_float16(&self) -> bool {
        float16_enabled(self.0.physical)
    }

    pub(crate) fn same_device(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// The most bytes of one buffer this device makes (`maxBufferSize`, at most
    /// `maxMemoryAllocationSize`): [`crate::DeviceBuffer::new`] refuses a larger one by name, and
    /// an arena that is larger is cut into buffers under it (#257).
    pub fn max_buffer_size(&self) -> u64 {
        self.physical().max_buffer_size
    }

    /// How the device takes memory that the host reads and writes too: the RAM tier of experts,
    /// and K and V beyond VRAM (#438). AMD's drivers take only memory they allocate themselves
    /// (amdgpu faults imported host pages in again at every submission); the others import the
    /// host's own pages. `ARES_TEST_VULKAN_HOST_PAGES` (`allocated` or `imported`) overrides it,
    /// for tests.
    pub fn host_rule(&self) -> crate::HostRule {
        self.physical().host_rule
    }

    /// Whether the device imports the host's own pages ([`Device::host_rule`] is `Import`).
    pub fn imports_host_pages(&self) -> bool {
        self.physical().host_rule == crate::HostRule::Import
    }

    /// Whether the kernel counts the memory this device's driver allocates for the host in the
    /// process's resident set (`VmRSS`): not for AMD's drivers, whose host memory is the GPU
    /// driver's own (`amdgpu`'s GTT, outside the process's pages); [`crate::host_bytes_outside_rss`]
    /// sums what is outside. A rule by driver, checked by a test on the device at hand (#438).
    pub fn host_memory_in_rss(&self) -> bool {
        !crate::instance::is_amd_driver(self.info().driver_id)
    }

    /// Whether the driver can import host pages at all, whatever [`Device::host_rule`] says of
    /// whether it should: the buffers that several devices share (a step's record) are imports
    /// into every device that can, as the cost of an import is the more the larger it is.
    pub fn can_import_host(&self) -> bool {
        self.physical().can_import_host
    }

    /// `maxMemoryAllocationCount`: the most allocations the device has live at once (the
    /// driver's memory for the host takes one per piece).
    pub fn max_allocations(&self) -> u32 {
        self.physical().max_allocations
    }

    /// Whether the device's memory is the system's (an integrated GPU): one pool of memory for
    /// the device and the host, so the plan counts it once and nothing is copied from RAM to
    /// "VRAM" (#207).
    pub fn unified_memory(&self) -> bool {
        self.physical().unified_memory
    }

    /// How a step on this device hands the experts' decode kernels a record whose misses the
    /// host has seen to (#214): [`crate::Handoff::of`] its memory.
    pub fn handoff(&self) -> crate::Handoff {
        crate::Handoff::of(self.unified_memory())
    }

    /// [`Device::handoff`] and why, and whether it was measured on devices of this class
    /// ([`crate::Handoff::note`]), for the log at load.
    pub fn handoff_note(&self) -> String {
        crate::Handoff::note(self.info().vendor_id, self.unified_memory())
    }

    /// Free and total video memory as the driver sees it now. With
    /// `VK_EXT_memory_budget` (every current desktop driver) `free` is the
    /// heap's budget minus its usage, and other processes count against it;
    /// the budget is a little below the heap's size, so `free` is what a
    /// process may allocate before the driver starts evicting, which is
    /// slightly less than what `nvidia-smi` shows as free. Without it, `free`
    /// is the total minus what this crate has allocated.
    pub fn mem_info(&self) -> Result<MemInfo> {
        let physical = self.0.physical;
        let total = physical.info.total_memory;
        let free = match self.heap_free(physical.device_heap as u32) {
            Some(free) => free,
            None => total.saturating_sub(self.0.allocated.load(Ordering::Relaxed)),
        };
        Ok(MemInfo { free: free.min(total), total })
    }

    /// What this process holds in the device's memory heap by the driver's count
    /// (`VK_EXT_memory_budget`'s usage, which counts a buffer in the heap of its memory type
    /// wherever the kernel placed it); `None` without the extension. Other programs do not
    /// count here, so a difference of two readings is what the process took in between.
    pub fn own_usage(&self) -> Option<u64> {
        let (_, usage) = self.budget()?;
        usage.get(self.0.physical.device_heap).copied()
    }

    /// The driver's budget and this process's usage of every heap, in the heaps' order
    /// (`VK_EXT_memory_budget`); `None` without the extension.
    pub(crate) fn budget(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        let physical = self.0.physical;
        if !physical.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: the extension is supported (and was enabled when the device was opened); the
        // physical device belongs to the instance.
        unsafe {
            self.0.instance.raw.get_physical_device_memory_properties2(physical.raw, &mut props)
        };
        let count = physical.memory.memory_heap_count as usize;
        Some((budget.heap_budget[..count].to_vec(), budget.heap_usage[..count].to_vec()))
    }

    /// What the driver's budget leaves free in heap `heap` now: the budget less this process's
    /// usage, where other processes count against the budget; `None` without
    /// `VK_EXT_memory_budget`.
    pub(crate) fn heap_free(&self, heap: u32) -> Option<u64> {
        let (budget, usage) = self.budget()?;
        let heap = heap as usize;
        Some(budget.get(heap)?.saturating_sub(*usage.get(heap)?))
    }

    /// What the kernel counts of this process's memory on the device, per region of the kernel
    /// driver, where Linux reports it (`placement::kernel_memory`): with it, memory allocated
    /// for the device that the kernel placed in system memory shows.
    pub fn kernel_memory(&self) -> Option<KernelMemory> {
        crate::placement::kernel_memory(&self.info().pci?.to_string())
    }

    pub(crate) fn count_allocation(&self, bytes: u64) {
        self.0.allocated.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn count_release(&self, bytes: u64) {
        self.0.allocated.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// The queue of `role`; an error where the device has no such queue.
    pub(crate) fn queue(&self, role: Role) -> Result<&Queue> {
        match role {
            Role::Compute => Ok(&self.0.queue),
            Role::Transfer => self.0.copy_queue.as_ref().ok_or_else(|| Error::Unsupported {
                device: self.info().name.clone(),
                reason: "it has no queue to copy on beside its compute queue".into(),
            }),
        }
    }

    /// Submits one batch to the queue of `role`. `waits` are timeline
    /// semaphore values the batch waits for before it starts; `signals` are
    /// timeline values the batch sets when it has finished (the stream's own
    /// first); `fence` is signalled too when it is not null.
    pub(crate) fn submit(
        &self,
        role: Role,
        command_buffers: &[vk::CommandBuffer],
        waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
        fence: vk::Fence,
    ) -> Result<()> {
        let wait_semaphores: Vec<vk::Semaphore> = waits.iter().map(|w| w.0).collect();
        let wait_values: Vec<u64> = waits.iter().map(|w| w.1).collect();
        let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let signal_semaphores: Vec<vk::Semaphore> = signals.iter().map(|s| s.0).collect();
        let signal_values: Vec<u64> = signals.iter().map(|s| s.1).collect();
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(command_buffers)
            .signal_semaphores(&signal_semaphores)
            .push_next(&mut timeline);
        let queue = self.queue(role)?;
        let _device = self.0.device_lock.as_ref().map(lock);
        let _queue = queue.lock.as_ref().map(lock);
        // The host's time in the driver's submission, for the step profile: on RADV it grows
        // with the bytes of host memory the device imports (#182).
        let begun = std::time::Instant::now();
        // SAFETY: the queue is externally synchronised by the locks, or internally by the
        // driver (the device was opened with the flag, and the policy takes the queue's lock
        // only without it); every handle in the batch is alive, and the caller keeps the
        // command buffers and semaphores alive until the batch has finished.
        let submitted = unsafe { self.0.raw.queue_submit(queue.raw, &[submit], fence) };
        let took = begun.elapsed().as_nanos() as u64;
        self.0.submit_ns.fetch_add(took, Ordering::Relaxed);
        self.0.submits.fetch_add(1, Ordering::Relaxed);
        if role == Role::Transfer {
            self.0.copy_submit_ns.fetch_add(took, Ordering::Relaxed);
            self.0.copy_submits.fetch_add(1, Ordering::Relaxed);
        }
        submitted.map_err(|result| {
            // The driver is asked about the fault of a lost device, and of no other failure.
            let report = (result == vk::Result::ERROR_DEVICE_LOST).then(|| self.lost_report());
            crate::error::submission_error("vkQueueSubmit", result, &self.heaps(), report)
        })
    }

    /// What each memory heap of the device holds and allows now, in the heaps' order.
    pub fn heaps(&self) -> Vec<HeapState> {
        let memory = &self.0.physical.memory;
        let (budget, usage) = self.budget().unzip();
        memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .enumerate()
            .map(|(index, heap)| HeapState {
                index: index as u32,
                size: heap.size,
                budget: budget.as_ref().and_then(|b| b.get(index).copied()),
                usage: usage.as_ref().and_then(|u| u.get(index).copied()),
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            })
            .collect()
    }

    /// The heap that page-locked host memory for this device lives in: the driver's memory the
    /// host maps ([`crate::PinnedBuffer::for_device`]) and imports of host pages alike (amdgpu's
    /// GTT, which every submission must be able to make resident, #346). `None` where the device
    /// has no memory type for it.
    pub fn host_heap(&self) -> Option<HeapState> {
        let memory = &self.0.physical.memory;
        let ty = crate::memory::pick_memory_type(memory, u32::MAX, crate::memory::HOST_RULES)?;
        let heap = memory.memory_types[ty as usize].heap_index as usize;
        self.heaps().into_iter().nth(heap)
    }

    /// What the driver reports of the faults of this device (`VK_EXT_device_fault`): the
    /// description, the addresses that faulted (with the buffer of this device that holds a read
    /// or a write) and the vendor's codes. [`FaultReport::Unavailable`] where the device is not
    /// opened with the extension. It asks the driver every time.
    ///
    /// Only for a device that is lost: the Vulkan specification makes it invalid to ask
    /// `vkGetDeviceFaultInfoEXT` of any other (VUID-vkGetDeviceFaultInfoEXT-device-07336), and
    /// what a driver does then is undefined (NVIDIA's answers `ERROR_UNKNOWN`; another may
    /// crash). It is not public for that reason; the only caller is [`Device::lost_report`].
    fn fault_report(&self) -> FaultReport {
        let Some(fault) = &self.0.fault else {
            return FaultReport::Unavailable;
        };
        // A copy of the registry, so that no lock is held while the driver is asked.
        let buffers = self.0.buffers.read().unwrap_or_else(PoisonError::into_inner).clone();
        crate::fault::query(fault, |address| crate::fault::buffer_of(&buffers, address))
    }

    /// What the driver reports of the fault of this device, which has just been found lost
    /// (`ERROR_DEVICE_LOST`): the driver is asked once per device, however many streams see the
    /// loss, and the answer of the first time is kept.
    pub(crate) fn lost_report(&self) -> FaultReport {
        self.0.lost.get_or_init(|| self.fault_report()).clone()
    }

    /// Waits until the timeline `semaphore` has reached `value`, in the way
    /// the device was opened to wait.
    pub(crate) fn wait_timeline(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        if value == 0 {
            return Ok(());
        }
        // A wait for a value the timeline has reached is no wait.
        if self.timeline_value(semaphore)? >= value {
            return Ok(());
        }
        let begun = std::time::Instant::now();
        let waited = self.wait_timeline_in(semaphore, value);
        self.0.host_waits.fetch_add(1, Ordering::Relaxed);
        self.0.host_wait_ns.fetch_add(begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
        waited
    }

    fn wait_timeline_in(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        match self.0.wait {
            Wait::Block => {
                let semaphores = [semaphore];
                let values = [value];
                let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
                // SAFETY: the semaphore is alive; the caller holds it.
                unsafe { self.0.raw.wait_semaphores(&info, u64::MAX) }
                    .check_lost(self, "vkWaitSemaphores")
            }
            Wait::Spin | Wait::Yield => {
                while self.timeline_value(semaphore)? < value {
                    if self.0.wait == Wait::Yield {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
                Ok(())
            }
        }
    }

    /// The current value of a timeline semaphore.
    pub(crate) fn timeline_value(&self, semaphore: vk::Semaphore) -> Result<u64> {
        // SAFETY: the semaphore is alive; the caller holds it.
        unsafe { self.0.raw.get_semaphore_counter_value(semaphore) }
            .check_lost(self, "vkGetSemaphoreCounterValue")
    }

    /// Waits until everything enqueued on the device has finished: every
    /// stream is flushed first, so commands that were recorded and not yet
    /// submitted are included.
    ///
    /// Work another thread records after this call has taken its snapshot of
    /// the streams is not waited for.
    pub fn synchronize(&self) -> Result<()> {
        let streams: Vec<Arc<StreamInner>> = {
            let mut registry = lock(&self.0.streams);
            registry.retain(|stream| stream.strong_count() > 0);
            registry.iter().filter_map(Weak::upgrade).collect()
        };
        let mut first_error = None;
        for stream in &streams {
            if let Err(error) = stream.drain() {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Submits what every stream of the device has recorded, without waiting.
    pub(crate) fn flush_streams(&self) {
        let streams: Vec<Arc<StreamInner>> = {
            let registry = lock(&self.0.streams);
            registry.iter().filter_map(Weak::upgrade).collect()
        };
        for stream in &streams {
            let _ = stream.flush(true);
        }
    }

    /// The work the copy queue's streams have submitted so far, as (stream, last submission): a
    /// synchronous copy through the device's staging memory ([`crate::DeviceBuffer::write`]) runs
    /// on the compute queue, and waits for it so that it comes after what was submitted to the
    /// copy queue, as it does after what was submitted to its own. The streams are returned so
    /// that their timelines stay alive until the copy has run. Empty on a device without a copy
    /// queue, and for work that is only recorded in a stream (its owner flushes it).
    pub(crate) fn copy_queue_work(&self) -> Vec<(Arc<StreamInner>, vk::Semaphore, u64)> {
        if self.0.copy_queue.is_none() {
            return Vec::new();
        }
        let streams: Vec<Arc<StreamInner>> = {
            let mut registry = lock(&self.0.streams);
            registry.retain(|stream| stream.strong_count() > 0);
            registry.iter().filter_map(Weak::upgrade).collect()
        };
        streams
            .into_iter()
            .filter_map(|stream| {
                let (timeline, value) = stream.copy_queue_work()?;
                Some((stream, timeline, value))
            })
            .collect()
    }

    pub(crate) fn register_stream(&self, stream: &Arc<StreamInner>) {
        let mut registry = lock(&self.0.streams);
        registry.retain(|stream| stream.strong_count() > 0);
        registry.push(Arc::downgrade(stream));
    }

    pub(crate) fn register_buffer(&self, address: DevicePtr, buffer: vk::Buffer, len: u64) {
        let mut buffers = self.0.buffers.write().unwrap_or_else(PoisonError::into_inner);
        buffers.insert(address.as_raw(), (buffer, len));
    }

    pub(crate) fn unregister_buffer(&self, address: DevicePtr) {
        let mut buffers = self.0.buffers.write().unwrap_or_else(PoisonError::into_inner);
        buffers.remove(&address.as_raw());
    }

    /// The buffer that contains the `len` bytes at `ptr`, and the offset of
    /// `ptr` in it. Fails when the range is not inside one live buffer of this
    /// device.
    pub(crate) fn resolve(&self, ptr: DevicePtr, len: u64) -> Result<(vk::Buffer, u64)> {
        let buffers = self.0.buffers.read().unwrap_or_else(PoisonError::into_inner);
        let found = buffers.range(..=ptr.as_raw()).next_back();
        if let Some((start, (buffer, buffer_len))) = found {
            let offset = ptr.as_raw() - start;
            if offset.checked_add(len).is_some_and(|end| end <= *buffer_len) {
                return Ok((*buffer, offset));
            }
        }
        Err(Error::invalid(
            "device address",
            format!(
                "{len} bytes at {:#x} are not inside one live buffer of {:?}",
                ptr.as_raw(),
                self
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_queue_that_synchronizes_itself_takes_no_lock_of_the_hosts() {
        // AMD and Intel with the extension: one queue, no lock at all; two queues, none either.
        for vendor in [0x1002, 0x8086] {
            for queues in [1, 2] {
                let policy = LockPolicy::of(vendor, true, queues);
                assert_eq!(policy, LockPolicy { device_wide: false, per_queue: false });
            }
        }
        // NVIDIA with one queue: the queue is its own.
        assert!(!LockPolicy::of(VENDOR_NVIDIA, true, 1).device_wide);
    }

    #[test]
    fn nvidia_submits_to_its_two_queues_under_one_lock_for_the_device() {
        let policy = LockPolicy::of(VENDOR_NVIDIA, true, 2);
        assert_eq!(policy, LockPolicy { device_wide: true, per_queue: false });
        // Without the extension each queue is locked too, after the device's lock.
        let policy = LockPolicy::of(VENDOR_NVIDIA, false, 2);
        assert_eq!(policy, LockPolicy { device_wide: true, per_queue: true });
        // Other vendors' two queues are locked one by one.
        let policy = LockPolicy::of(0x1002, false, 2);
        assert_eq!(policy, LockPolicy { device_wide: false, per_queue: true });
    }

    #[test]
    fn the_locks_are_named_in_the_log() {
        let note =
            |vendor, sync, queues| LockPolicy::of(vendor, sync, queues).describe(vendor, sync);
        assert_eq!(note(0x1002, true, 1), "submits without a lock, queues internally synchronized");
        assert_eq!(
            note(VENDOR_NVIDIA, true, 2),
            "submits under one lock for the device (NVIDIA), queues internally synchronized"
        );
        assert_eq!(
            note(0x1002, false, 1),
            "submits under one lock for each queue, queues not internally synchronized"
        );
        assert!(note(VENDOR_NVIDIA, false, 2).contains("the device and one for each queue"));
    }

    /// A first submission that fails (or never finishes, with `hung`), as a test makes it.
    fn fails(hung: bool) -> impl Fn(&Device) -> std::result::Result<(), CopyQueueFailure> {
        move |_| Err(CopyQueueFailure { why: "a made-up fault".into(), hung })
    }

    /// A copy queue that fails its first submission, or never answers, does not keep the device
    /// from opening: the device is opened again without it and serves as it did before the queue
    /// was added, and says why (#439, review). `ARES_TEST_VULKAN=1`; the failure is made up, as no
    /// card here has a broken queue.
    #[test]
    fn a_copy_queue_that_fails_its_first_submission_is_given_up_and_the_device_serves() {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            return;
        }
        let listed = crate::devices().unwrap();
        for ordinal in crate::testing::test_devices().unwrap() {
            if listed[ordinal as usize].transfer_queue.is_none() {
                continue;
            }
            let name = &listed[ordinal as usize].name;
            for (case, device) in [
                ("failed", Device::open_checked(ordinal, Wait::default(), true, &fails(false))),
                ("hung", Device::open_checked(ordinal, Wait::default(), true, &fails(true))),
                (
                    "switched off",
                    Device::open_checked(ordinal, Wait::default(), false, &|_| {
                        panic!("no copy queue to check")
                    }),
                ),
            ] {
                let device = device.unwrap();
                eprintln!("{name}, {case}: {}", device.copies_note());
                assert_eq!(device.transfer_queue(), None, "{name}, {case}");
                assert!(device.queue(Role::Transfer).is_err(), "{name}, {case}");
                assert_eq!(device.sharing_families(), None, "{name}, {case}");
                assert_eq!(
                    device.copy_queue_failure(),
                    (case != "switched off").then_some("a made-up fault"),
                    "{name}, {case}"
                );
                // The copies stay on the compute queue, and the choice says why.
                let choice = device.choose_copy_queue(2 << 20).unwrap();
                assert_eq!(choice.queue, crate::CopyQueue::Compute, "{name}, {case}");
                assert!(
                    matches!(
                        (&choice.stays, case),
                        (Some(crate::Stays::QueueFailed(_) | crate::Stays::Switch), _)
                            | (Some(crate::Stays::NoQueue), "switched off")
                    ),
                    "{name}, {case}: {choice:?}"
                );
                assert!(!crate::Stream::copies(&device).unwrap().is_on_transfer_queue());
                // The device serves: a buffer takes data and gives it back through a stream.
                let buffer = crate::DeviceBuffer::new(&device, 1 << 20).unwrap();
                let data: Vec<u8> = (0..1usize << 20).map(|i| (i * 7 % 251) as u8).collect();
                buffer.write(0, &data).unwrap();
                let stream = crate::Stream::new(&device).unwrap();
                // SAFETY: the range is inside the buffer, aligned to words.
                unsafe { stream.fill(buffer.ptr(), 0x33, 4096).unwrap() };
                stream.synchronize().unwrap();
                let mut back = vec![0u8; 1 << 20];
                buffer.read(0, &mut back).unwrap();
                assert!(back[..4096].iter().all(|b| *b == 0x33), "{name}, {case}");
                assert_eq!(back[4096..], data[4096..], "{name}, {case}");
            }
        }
    }
}
