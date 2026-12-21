//! The Vulkan instance, and what the loader reports about the physical
//! devices.
//!
//! The instance is created once per process and never destroyed, like the
//! driver of the CUDA layer: it holds no device memory, and every logical
//! device opened later borrows it for the rest of the process.

use std::sync::OnceLock;

use ash::{Entry, vk};

use crate::device::{
    ComponentType, CooperativeMatrix, DeviceInfo, DeviceType, PciAddress, TransferQueueInfo,
};
use crate::error::{Check, Error, Result};
use crate::gate::{self, DeviceFacts, DotFacts, MatrixGate};

/// The Vulkan version this crate is written against. Buffer device addresses,
/// timeline semaphores and subgroup operations are core in it, so a device
/// that reports at least this version needs none of their extensions.
pub(crate) const REQUIRED_API: u32 = vk::API_VERSION_1_2;

/// Push constants are how a kernel receives its addresses and sizes. 128 bytes
/// is the most every Vulkan device guarantees.
pub(crate) const PUSH_CONSTANT_BYTES: u32 = 128;

/// The least subgroup width the kernels allow: a workgroup of 256 invocations
/// then has at most 32 subgroups, which is what their reductions are sized for.
pub(crate) const MIN_SUBGROUP_SIZE: u32 = 8;

/// The most invocations in a workgroup of any kernel of a fixed size (the attention probe
/// takes what the device allows, [`Physical::max_workgroup_size`]). A pipeline that requires
/// a subgroup width must fit `width * maxComputeWorkgroupSubgroups` invocations, so a width is
/// requested only where this many fit.
pub(crate) const LARGEST_WORKGROUP: u32 = 256;

/// Whether [`without_cooperative_matrices`] was asked for.
static PLAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A switch for tests: the devices this process describes report no cooperative matrices, so
/// that the kernels take the paths of a device without them (the prompt kernels on tiles in
/// shared memory, the file's layout for every matrix) on a device that has them. It must be called
/// before the first device is described or opened, and is refused after.
pub fn without_cooperative_matrices() -> Result<()> {
    if INSTANCE.get().is_some() {
        return Err(Error::invalid(
            "without_cooperative_matrices",
            "the devices were described already; call it before anything else of the crate",
        ));
    }
    PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Whether [`check_cooperative_matrices`] was asked for.
static CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A switch for tests: devices whose cooperative matrices are trusted ([`MatrixGate::Trusted`])
/// are checked at load as if they were not ([`MatrixGate::Checked`]), so that the check against
/// the host runs on the cards there are. It must be called before the first device is described
/// or opened, and is refused after.
pub fn check_cooperative_matrices() -> Result<()> {
    if INSTANCE.get().is_some() {
        return Err(Error::invalid(
            "check_cooperative_matrices",
            "the devices were described already; call it before anything else of the crate",
        ));
    }
    CHECKED.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// The subgroup width [`require_subgroup_size`] asked for (0: none).
static FORCED_SUBGROUP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn forced_subgroup_size() -> Option<u32> {
    match FORCED_SUBGROUP.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// A switch for tests: every pipeline of the devices this process describes requires
/// subgroups of `lanes` invocations, where a device can run them (`VK_EXT_subgroup_size_control`,
/// the width within its range for compute shaders), so that the kernels run in the shapes of
/// other vendors' devices (AMD's 64, Intel's 16) on a device whose own width is another, and
/// at the width asked for on a device whose compiler would pick one per pipeline. The tile
/// kernels, which are written for exactly 32, keep requiring 32. A device that cannot keeps
/// the width the engine would give it; `ares_vulkan::test_devices` skips it by name.
/// It must be called before the first device is described or opened, and is refused after.
pub fn require_subgroup_size(lanes: u32) -> Result<()> {
    if INSTANCE.get().is_some() {
        return Err(Error::invalid(
            "require_subgroup_size",
            "the devices were described already; call it before anything else of the crate",
        ));
    }
    if !lanes.is_power_of_two() {
        return Err(Error::invalid(
            "require_subgroup_size",
            format!("{lanes} is not a power of two"),
        ));
    }
    FORCED_SUBGROUP.store(lanes, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Whether [`with_processor_devices`] was asked for.
static PROCESSORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A switch for tests: processor-based devices (Mesa's lavapipe, `llvmpipe` in its name) are
/// described and opened like the others, as `DeviceType::Other`, so that the twin tests run
/// on a device with other subgroup widths (4, 8 or 16, with the processor's vectors) on a
/// machine without such a GPU. The engine never lists them. It must be called before the
/// first device is described or opened, and is refused after.
pub fn with_processor_devices() -> Result<()> {
    if INSTANCE.get().is_some() {
        return Err(Error::invalid(
            "with_processor_devices",
            "the devices were described already; call it before anything else of the crate",
        ));
    }
    PROCESSORS.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// What a device reports about the widths of its subgroups in compute shaders.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WidthFacts {
    /// `subgroupSize`: the width `gl_SubgroupSize` holds in a pipeline that requires none.
    pub(crate) own: u32,
    /// The least and the most invocations of a subgroup (`minSubgroupSize`,
    /// `maxSubgroupSize`), when the device lists `VK_EXT_subgroup_size_control`.
    pub(crate) range: Option<(u32, u32)>,
    /// Whether a compute pipeline can require a width (`subgroupSizeControl`, and compute in
    /// `requiredSubgroupSizeStages`).
    pub(crate) controlled: bool,
    /// `maxComputeWorkgroupSubgroups`.
    pub(crate) max_subgroups: u32,
}

/// The width the kernels of a device run at, as [`choose_width`] decides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Width {
    /// The width the kernels see.
    pub(crate) lanes: u32,
    /// The width every pipeline requires, when one must be required.
    pub(crate) required: Option<u32>,
    /// Whether every pipeline runs in subgroups of `lanes`. It is not so on a device that picks
    /// a width per pipeline and can require none the kernels can take: its pipelines then run
    /// at any width of its range.
    pub(crate) fixed: bool,
    /// Whether a pipeline can run in subgroups of exactly 32 (the tile kernels).
    pub(crate) runs_32: bool,
    /// The narrowest subgroup a pipeline may run in: `lanes` where the width is fixed, the
    /// least of the range where it is not.
    pub(crate) narrowest: u32,
}

/// The subgroup width the kernels of a device run at, decided from what it reports.
///
/// The kernels are written for subgroups of 32 or a multiple of it (clusters of 32, warps of
/// 32 lanes inside a subgroup); the sampler and the first kernels take any width of at least
/// [`MIN_SUBGROUP_SIZE`].
///
/// - A device whose range for compute shaders is one width (NVIDIA's 32) runs that width, and
///   nothing is required: its pipelines are made as they always were.
/// - A device whose range is wider picks a width for each pipeline where none is required
///   (Intel's compiler takes SIMD8, 16 or 32 per shader; with SPIR-V 1.5, `gl_SubgroupSize`
///   still reads the 32 it reports, and the subgroups of a narrower pipeline are 32 wide with
///   lanes missing). Every pipeline of such a device requires a width: its own where that is
///   32 or a multiple (which of two such widths is faster is not measured, so none is chosen
///   over the device's), else 32, else its own (for the kernels that take any width).
/// - A device whose own width is not a multiple of 32 requires 32 where it can.
/// - [`require_subgroup_size`] replaces all of these with the width it asks for, which is then
///   required wherever the device allows it, also where it is a device's only width.
///
/// A width is required only where the device allows it: in its range, for compute shaders,
/// with every workgroup of the kernels ([`LARGEST_WORKGROUP`]) in at most
/// `maxComputeWorkgroupSubgroups` subgroups of it. A device that picks widths and allows none
/// of the candidates is not `fixed`, and what needs a fixed width is refused on it by name.
pub(crate) fn choose_width(facts: WidthFacts, forced: Option<u32>) -> Width {
    let allowed = |n: u32| {
        facts.controlled
            && facts.range.is_some_and(|(least, most)| least <= n && n <= most)
            && n.saturating_mul(facts.max_subgroups) >= LARGEST_WORKGROUP
    };
    let picks = facts.range.is_some_and(|(least, most)| least < most);
    let candidates: Vec<u32> = match forced {
        Some(n) => vec![n],
        None if picks => {
            let own = facts.own.is_multiple_of(32).then_some(facts.own);
            own.into_iter().chain([32, facts.own]).collect()
        }
        None if !facts.own.is_multiple_of(32) => vec![32],
        None => vec![],
    };
    // On a device of one width, requiring that width changes nothing: it is left out, so that
    // such a device's pipelines stay exactly what they were. The test switch requires it all
    // the same (legal, and the same width), so that the path of a required width and full
    // subgroups runs on such a device too.
    let required = candidates
        .into_iter()
        .find(|&n| allowed(n) && (picks || forced.is_some() || n != facts.own));
    let lanes = required.unwrap_or(facts.own);
    let fixed = required.is_some() || !picks;
    Width {
        lanes,
        required,
        fixed,
        runs_32: allowed(32) || (lanes == 32 && fixed),
        narrowest: match (fixed, facts.range) {
            (false, Some((least, _))) => least,
            _ => lanes,
        },
    }
}

/// The shared memory the sampler's histograms need in a workgroup: 2048 bins of four 32-bit
/// words, and a small area for the reductions.
pub(crate) const SAMPLER_SHARED_BYTES: u32 = 2048 * 4 * 4 + 256;

/// The workgroup the sampler's kernels are written for.
pub(crate) const SAMPLER_WORKGROUP: u32 = 256;

/// Why the sampler cannot run on a device that reports these, if it cannot: `shader_float64`
/// (`shaderFloat64`), the bytes of shared memory of a workgroup and the invocations of the
/// largest workgroup.
pub(crate) fn sampler_requirements(
    shader_float64: bool,
    shared_memory: u32,
    workgroup: u32,
) -> Option<String> {
    if !shader_float64 {
        Some(
            "it lacks shaderFloat64: the sampler's entropy, deviation, dynamic temperature and \
             mirostat are IEEE double-precision arithmetic that the host repeats bit for bit"
                .to_owned(),
        )
    } else if shared_memory < SAMPLER_SHARED_BYTES {
        Some(format!(
            "its workgroups have {shared_memory} bytes of shared memory, the histograms need \
             {SAMPLER_SHARED_BYTES}"
        ))
    } else if workgroup < SAMPLER_WORKGROUP {
        Some(format!(
            "its workgroups have {workgroup} invocations, at least {SAMPLER_WORKGROUP} are needed"
        ))
    } else {
        None
    }
}

pub(crate) struct Instance {
    /// Keeps the loader library mapped for as long as the instance lives.
    _entry: Entry,
    pub(crate) raw: ash::Instance,
    /// Every non-software device, in the loader's order.
    pub(crate) physical: Vec<Physical>,
}

/// A physical device and the facts about it that opening and using it need.
pub(crate) struct Physical {
    pub(crate) raw: vk::PhysicalDevice,
    pub(crate) info: DeviceInfo,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    /// The heap that `info.total_memory` is the size of, and that `mem_info`
    /// reports on.
    pub(crate) device_heap: usize,
    /// The queue family the engine runs its kernels on; `u32::MAX` when there is none.
    pub(crate) queue_family: u32,
    pub(crate) timestamp_valid_bits: u32,
    /// The timestamp bits of the copy queue's family (0: its queue writes none).
    pub(crate) transfer_timestamp_bits: u32,
    /// Whether the copy queue's family resets a query pool in a command buffer
    /// (`vkCmdResetQueryPool` needs a queue that draws or computes; the second queue of the
    /// compute family does, a family that only copies does not).
    pub(crate) transfer_resets_queries: bool,
    /// Whether the device resets a query pool from the host (`hostQueryReset`, core in 1.2),
    /// which a copy queue that cannot reset in a command buffer needs for its timestamps.
    pub(crate) host_query_reset: bool,
    /// Whether the device implements `VK_KHR_internally_synchronized_queues` and says it can
    /// run its queues without the host's locks ([`InternallySynchronizedQueues`]).
    pub(crate) internally_synchronized: bool,
    /// Nanoseconds per timestamp tick.
    pub(crate) timestamp_period: f32,
    pub(crate) max_work_group_count: [u32; 3],
    /// Whether `VK_EXT_memory_budget` is available (it is then enabled when
    /// the device is opened).
    pub(crate) memory_budget: bool,
    /// Why the engine cannot use this device, if it cannot.
    pub(crate) unusable: Option<String>,
    /// What the engine does with the device's cooperative matrices, and why (`gate::matrix_gate`).
    pub(crate) matrix_gate: MatrixGate,
    /// The class of the device's architecture, as far as its properties tell it. Kept for a
    /// kernel that must stay off on an architecture (attention on cooperative matrices, on
    /// Turing).
    #[allow(dead_code)]
    pub(crate) architecture: gate::Architecture,
    /// Whether the device is opened with `VK_EXT_device_fault` (its feature `deviceFault`), so
    /// that the cause of a lost device can be asked of the driver (`Device::lost_report`).
    pub(crate) device_fault: bool,
    /// Why the quantized weight kernels (`mmvq_*`, `quantize_act`) cannot run
    /// here, if they cannot. They need integer dot products, 8- and 16-bit
    /// buffer access and clustered subgroup operations; every desktop GPU of the
    /// last few years has them, so this is `None` there.
    pub(crate) quantized_unsupported: Option<String>,
    /// Why the attention kernels cannot run here, if they cannot: what the quantized
    /// kernels need, plus shuffles within a subgroup (the codec's butterflies) and
    /// `max_shared_memory` for the smallest kernel.
    pub(crate) attention_unsupported: Option<String>,
    /// Why the sampler cannot run here, if it cannot: it does double-precision arithmetic
    /// (`shaderFloat64`) in the kernels that finish a stage, builds histograms of the tokens in
    /// [`SAMPLER_SHARED_BYTES`] of shared memory and reduces in workgroups of 256 invocations.
    pub(crate) sampler_unsupported: Option<String>,
    /// Whether the device runs double-precision arithmetic in shaders (`shaderFloat64`); it is
    /// switched on when the device is opened.
    pub(crate) shader_float64: bool,
    /// Whether the device runs f16 arithmetic in shaders (`shaderFloat16`); it is switched on
    /// when the device is opened. The f16 prefill kernels and the layer kernels that write f16
    /// activations need it.
    pub(crate) shader_float16: bool,
    /// Whether a shader can keep f16 values below the normal range (`shaderDenormPreserveFloat16`,
    /// asked for by the `DenormPreserve` execution mode): the tile kernels that sum f16 products
    /// in f16 need it, whose small products a driver that flushes them to zero (Intel's, by
    /// default) would drop.
    pub(crate) denorm_preserve_f16: bool,
    /// Bytes of shared memory a workgroup may use (`maxComputeSharedMemorySize`).
    pub(crate) max_shared_memory: u32,
    /// The most bytes of one buffer the driver promises to make ([`max_buffer_size`]).
    pub(crate) max_buffer_size: u64,
    /// Whether the device's memory is the system's (an integrated GPU: Intel's iGPUs, AMD's
    /// APUs): its device-local heap is system RAM, so nothing allocated there is "displaced"
    /// into system memory and no allocation waits for video memory the driver gives back
    /// (`placement`, #207).
    pub(crate) unified_memory: bool,
    /// Invocations in the largest workgroup of one dimension the device runs
    /// (`maxComputeWorkGroupInvocations` and `maxComputeWorkGroupSize[0]`), and, where the
    /// pipelines require a subgroup width, no more than that many subgroups of it make
    /// (`maxComputeWorkgroupSubgroups`).
    pub(crate) max_workgroup_size: u32,
    /// Every device extension the driver lists.
    pub(crate) extensions: Vec<String>,
    /// The subgroup width the engine's pipelines require (`VK_EXT_subgroup_size_control`),
    /// when one must be required ([`choose_width`]): on a device whose compiler picks a width
    /// per pipeline (Intel's 8, 16 or 32), on one whose own width is not 32 or a multiple (a
    /// CPU device's), or the width of [`require_subgroup_size`]. `info.subgroup_size` is the
    /// width the kernels then see. The tile kernels, written for exactly 32, require 32 on
    /// their own where the kernels run at another width ([`Self::runs_32`]).
    pub(crate) required_subgroup: Option<u32>,
    /// Whether every pipeline runs in subgroups of `info.subgroup_size` (`Width::fixed`).
    pub(crate) width_fixed: bool,
    /// Whether the device runs pipelines in subgroups of exactly 32: its kernels' width is 32,
    /// or it can require 32 for a pipeline (`Module::load_32`), with every workgroup of the
    /// kernels fitting in `maxComputeWorkgroupSubgroups` subgroups of 32.
    pub(crate) runs_32: bool,
    /// Whether the device runs every subgroup of a workgroup full (`computeFullSubgroups`), which
    /// a pipeline that requires a width asks for where its workgroup is a multiple of it.
    pub(crate) full_subgroups: bool,
    /// What the device can share with other devices and with host memory.
    pub(crate) sharing: Sharing,
    /// How the device takes memory the host uses too ([`host_rule`], #438).
    pub(crate) host_rule: HostRule,
    /// Whether the driver can import host pages at all (`VK_EXT_external_memory_host`), whatever
    /// the rule says of whether it should.
    pub(crate) can_import_host: bool,
    /// `maxMemoryAllocationCount`: the most allocations the device has live at once.
    pub(crate) max_allocations: u32,
}

impl Physical {
    /// The queue families that use a buffer, where they are two: the compute family and a family
    /// of its own for copies. Every buffer of the engine is then shared by both
    /// (`SHARING_MODE_CONCURRENT`), which for a buffer costs nothing and needs no hand-over of
    /// ownership between the queues. `None` where one family uses them all.
    pub(crate) fn sharing_families(&self) -> Option<[u32; 2]> {
        shared_families(self.queue_family, self.info.transfer_queue)
    }

    /// Whether the tile kernels (exactly 32) must require 32: wherever the kernels do not run at
    /// a fixed 32. `Module::function_with` requires it then, and `Device::open` enables the
    /// extension for it; one condition, so the two cannot disagree.
    pub(crate) fn tiles_require_32(&self) -> bool {
        !(self.info.subgroup_size == 32 && self.width_fixed)
    }
}

/// How a device takes memory that the host reads and writes too: the engine's RAM tier of
/// experts, and K and V beyond VRAM (#438).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostRule {
    /// The host's own pages are imported in place (`VK_EXT_external_memory_host`): no copy,
    /// and the device reads what the host maps.
    Import,
    /// Only memory the driver allocates, which the host maps. The host's own pages are
    /// refused by name.
    Allocate(AllocateWhy),
}

/// Why a device takes only memory the driver allocates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocateWhy {
    /// AMD's drivers (the `VkDriverId`): amdgpu faults every page of every imported allocation
    /// in again at each submission, so a step takes seconds once gigabytes are imported (#438).
    AmdDriver(i32),
    /// The driver has no `VK_EXT_external_memory_host`, so it cannot import at all.
    NoImport,
    /// The test switch `ARES_TEST_VULKAN_HOST_PAGES=allocated`.
    TestSwitch,
}

impl std::fmt::Display for HostRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HostRule::Import => f.write_str("host pages are imported in place"),
            HostRule::Allocate(AllocateWhy::AmdDriver(id)) => write!(
                f,
                "AMD's driver (driver id {id}) faults imported host pages in again at every \
                 submission"
            ),
            HostRule::Allocate(AllocateWhy::NoImport) => {
                f.write_str("the driver has no VK_EXT_external_memory_host")
            }
            HostRule::Allocate(AllocateWhy::TestSwitch) => {
                f.write_str("ARES_TEST_VULKAN_HOST_PAGES=allocated")
            }
        }
    }
}

/// `VkDriverId` of AMD's proprietary driver.
const DRIVER_AMD_PROPRIETARY: i32 = 1;
/// `VkDriverId` of AMDVLK.
const DRIVER_AMD_OPEN_SOURCE: i32 = 2;
/// `VkDriverId` of Mesa's RADV.
const DRIVER_MESA_RADV: i32 = 3;

/// Whether `driver_id` is one of AMD's drivers (the proprietary one, AMDVLK, RADV): all of them
/// run on amdgpu, which treats imported host pages as userptr buffers and looks every page of
/// each up again in every submission, and puts memory the driver allocates outside the
/// kernel's process accounting (#438).
pub(crate) fn is_amd_driver(driver_id: i32) -> bool {
    matches!(driver_id, DRIVER_AMD_PROPRIETARY | DRIVER_AMD_OPEN_SOURCE | DRIVER_MESA_RADV)
}

/// How a device takes host memory: by its driver, and by the test switch
/// (`ARES_TEST_VULKAN_HOST_PAGES`, read like `ARES_TEST_VULKAN_MAX_BUFFER`; any other value
/// counts as unset). In this order:
///
/// 1. `allocated`: the driver's memory, on any device (the paths of an AMD card on another).
/// 2. `imported`, where the device can import at all: imports, even on AMD's drivers (the
///    comparison with the rule, and the benchmark of imports).
/// 3. AMD's drivers: the driver's memory.
/// 4. A driver without `VK_EXT_external_memory_host`: the driver's memory, as it cannot import.
/// 5. Otherwise imports.
pub(crate) fn host_rule(driver_id: i32, can_import: bool, switch: Option<&str>) -> HostRule {
    let switch = switch.map(str::trim);
    if switch == Some("allocated") {
        return HostRule::Allocate(AllocateWhy::TestSwitch);
    }
    if switch == Some("imported") && can_import {
        return HostRule::Import;
    }
    if is_amd_driver(driver_id) {
        return HostRule::Allocate(AllocateWhy::AmdDriver(driver_id));
    }
    if !can_import {
        return HostRule::Allocate(AllocateWhy::NoImport);
    }
    HostRule::Import
}

/// The queue families the engine uses, as [`pick_queues`] chose them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueuePicks {
    /// The family the kernels run on.
    pub(crate) compute: Option<u32>,
    /// The queue the copies run on.
    pub(crate) transfer: Option<TransferQueueInfo>,
}

/// Flags of a family whose queues do other work than copies for the engine: video coding and
/// optical flow. A family with one of them is no queue for copies.
fn other_work() -> vk::QueueFlags {
    vk::QueueFlags::VIDEO_DECODE_KHR
        | vk::QueueFlags::VIDEO_ENCODE_KHR
        | vk::QueueFlags::OPTICAL_FLOW_NV
}

/// Picks the queue families of a device from what it lists.
///
/// Ported from llama.cpp's `ggml_vk_find_queue_family_index` (repository
/// <https://github.com/ggml-org/llama.cpp>, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` at commit
/// 075e6c75d97b12089026c8cfa78256ae3ba183da, MIT) and the way its device setup uses it, with
/// two changes of Ares': a family of video coding or optical flow is never chosen (it also lists
/// transfer, and among the transfer families the one with the fewest other capabilities wins,
/// not the first), and the result is a plain function of the list.
///
/// - **Compute:** the first family that can compute and cannot draw, which keeps the long
///   kernels clear of the desktop's graphics work; else the first that can compute.
/// - **Transfer:** a family that can copy and can neither compute nor draw, with no video or
///   optical-flow capability: the one with the fewest other capabilities (the first of
///   them); else, where the compute family has two queues or more, its second queue; else
///   none, and everything stays on the compute queue.
pub(crate) fn pick_queues(families: &[vk::QueueFamilyProperties]) -> QueuePicks {
    let can = |f: &vk::QueueFamilyProperties, flags: vk::QueueFlags| f.queue_flags.contains(flags);
    let compute = families
        .iter()
        .position(|f| can(f, vk::QueueFlags::COMPUTE) && !can(f, vk::QueueFlags::GRAPHICS))
        .or_else(|| families.iter().position(|f| can(f, vk::QueueFlags::COMPUTE)))
        .map(|family| family as u32);
    let Some(compute_family) = compute else {
        return QueuePicks { compute, transfer: None };
    };
    let busy = vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS | other_work();
    let dedicated = families
        .iter()
        .enumerate()
        .filter(|(index, f)| {
            *index as u32 != compute_family
                && f.queue_count > 0
                && can(f, vk::QueueFlags::TRANSFER)
                && (f.queue_flags & busy).is_empty()
        })
        .min_by_key(|(_, f)| f.queue_flags.as_raw().count_ones())
        .map(|(family, _)| TransferQueueInfo { family: family as u32, index: 0, dedicated: true });
    let transfer = dedicated.or_else(|| {
        (families[compute_family as usize].queue_count >= 2).then_some(TransferQueueInfo {
            family: compute_family,
            index: 1,
            dedicated: false,
        })
    });
    QueuePicks { compute, transfer }
}

/// `VK_KHR_internally_synchronized_queues`: the device's queues synchronize themselves, so the
/// host needs no lock around a submission to one, and threads submit to one queue at once. The
/// bindings this crate builds on predate the extension.
pub(crate) const INTERNALLY_SYNCHRONIZED_QUEUES: &std::ffi::CStr =
    c"VK_KHR_internally_synchronized_queues";

/// `VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR`, the flag of a queue made, and
/// fetched with `vkGetDeviceQueue2`, as internally synchronized.
pub(crate) const INTERNALLY_SYNCHRONIZED_QUEUE: vk::DeviceQueueCreateFlags =
    vk::DeviceQueueCreateFlags::from_raw(0x4);

/// The test switch `ARES_TEST_VULKAN_QUEUE_LOCKS=host`: the device is opened without the
/// extension, so that the host locks every queue as on a driver that has none (the path of
/// those drivers on a device that has it, and the comparison with it).
fn host_locks(switch: Option<&str>) -> bool {
    switch.map(str::trim) == Some("host")
}

/// `VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR`, which `ash` does not know: its
/// first raw structure in this crate. It is chained like the ones `ash` has.
#[repr(C)]
pub(crate) struct InternallySynchronizedQueues {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    pub(crate) internally_synchronized_queues: vk::Bool32,
}

impl InternallySynchronizedQueues {
    pub(crate) fn new(on: bool) -> Self {
        Self {
            s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
            p_next: std::ptr::null_mut(),
            internally_synchronized_queues: vk::Bool32::from(on),
        }
    }
}

// SAFETY: the structure is `repr(C)` and starts with `s_type` and `p_next` like every Vulkan
// structure that is chained; its type is `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_
// SYNCHRONIZED_QUEUES_FEATURES_KHR` (1000504000), and the specification lets it extend
// `VkPhysicalDeviceFeatures2` and `VkDeviceCreateInfo`.
unsafe impl vk::TaggedStructure for InternallySynchronizedQueues {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_504_000);
}
// SAFETY: see above.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for InternallySynchronizedQueues {}
// SAFETY: see above.
unsafe impl vk::ExtendsDeviceCreateInfo for InternallySynchronizedQueues {}

/// What a device can export and import, as the loader reports it (reading it
/// opens nothing). That a handle type is listed does not mean data crosses:
/// the mesh checks that with a real exchange when it is made.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sharing {
    /// Buffers of device memory can be exported to and imported from a file
    /// descriptor of the driver's own kind (`OPAQUE_FD`).
    pub(crate) opaque_fd: bool,
    /// The same for `DMA_BUF`.
    pub(crate) dma_buf: bool,
    /// Page-aligned host memory can be imported as a buffer
    /// (`VK_EXT_external_memory_host`).
    pub(crate) host_pointer: bool,
    /// The alignment host memory must have to be imported.
    pub(crate) host_alignment: u64,
    /// A timeline semaphore can be exported to and imported from a file
    /// descriptor (`OPAQUE_FD`).
    pub(crate) timeline_fd: bool,
    /// `VkPhysicalDeviceIDProperties::driverUUID`: memory and semaphores can only
    /// be shared between devices of one driver.
    pub(crate) driver_uuid: [u8; 16],
}

/// The families a buffer is shared by, for the compute family `compute` and the copy queue
/// `transfer` ([`Physical::sharing_families`]).
fn shared_families(compute: u32, transfer: Option<TransferQueueInfo>) -> Option<[u32; 2]> {
    let transfer = transfer?;
    (transfer.family != compute).then_some([compute, transfer.family])
}

/// `info` for a buffer that more than one family of queues uses (`Physical::sharing_families`):
/// shared by them all. One helper for every buffer of the crate and the probe of its memory
/// types, which must ask about the same buffer.
pub(crate) fn shared_by<'a>(
    info: vk::BufferCreateInfo<'a>,
    families: &'a Option<[u32; 2]>,
) -> vk::BufferCreateInfo<'a> {
    match families {
        Some(families) => {
            info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families)
        }
        None => info,
    }
}

/// The usage every buffer of this crate is made with.
pub(crate) const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

/// Device extensions that only share memory and semaphores. They are enabled
/// whenever the driver lists them: they change nothing for a device that
/// shares nothing.
pub(crate) const SHARING_EXTENSIONS: &[&std::ffi::CStr] = &[
    ash::khr::external_memory::NAME,
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::external_memory_host::NAME,
    ash::khr::external_semaphore::NAME,
    ash::khr::external_semaphore_fd::NAME,
];

static INSTANCE: OnceLock<std::result::Result<Instance, Error>> = OnceLock::new();

/// The process-wide instance, created on first use. Every later call returns
/// the same outcome, including the same error.
pub(crate) fn instance() -> Result<&'static Instance> {
    INSTANCE.get_or_init(Instance::create).as_ref().map_err(Clone::clone)
}

impl Instance {
    fn create() -> Result<Self> {
        // SAFETY: loading the loader runs its initialisers, which have no
        // preconditions on the calling process.
        let entry = unsafe { Entry::load() }.map_err(|e| Error::LibraryNotFound(e.to_string()))?;
        // SAFETY: the entry points were loaded from the loader just above.
        let version = unsafe { entry.try_enumerate_instance_version() }
            .check("vkEnumerateInstanceVersion")?
            .unwrap_or(vk::API_VERSION_1_0);
        if version < REQUIRED_API {
            return Err(Error::Unsupported {
                device: "the Vulkan loader".into(),
                reason: format!("it implements Vulkan {}, 1.2 is needed", version_string(version)),
            });
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"ares")
            .engine_name(c"ares")
            .api_version(REQUIRED_API);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `info` and the application info it points to are alive for
        // the call; no layers or extensions are requested.
        let raw = unsafe { entry.create_instance(&info, None) }.check("vkCreateInstance")?;
        // SAFETY: the instance was created just above.
        let handles =
            unsafe { raw.enumerate_physical_devices() }.check("vkEnumeratePhysicalDevices")?;
        let mut physical: Vec<Physical> =
            handles.into_iter().filter_map(|handle| describe(&entry, &raw, handle)).collect();
        for (ordinal, device) in physical.iter_mut().enumerate() {
            device.info.ordinal = ordinal as u32;
        }
        Ok(Self { _entry: entry, raw, physical })
    }
}

/// `(major, minor, patch)` of a packed Vulkan version.
pub(crate) fn unpack_version(version: u32) -> (u32, u32, u32) {
    (vk::api_version_major(version), vk::api_version_minor(version), vk::api_version_patch(version))
}

fn version_string(version: u32) -> String {
    let (major, minor, patch) = unpack_version(version);
    format!("{major}.{minor}.{patch}")
}

/// Reads everything about a physical device that does not need a logical one.
/// Returns `None` for processor-based implementations (llvmpipe and the like),
/// which the engine never uses (but a test may, [`with_processor_devices`]).
fn describe(entry: &Entry, instance: &ash::Instance, raw: vk::PhysicalDevice) -> Option<Physical> {
    // SAFETY: `raw` was enumerated from this live instance; the queries only
    // write the structures passed to them.
    let props = unsafe { instance.get_physical_device_properties(raw) };
    let device_type = match props.device_type {
        vk::PhysicalDeviceType::CPU if PROCESSORS.load(std::sync::atomic::Ordering::Relaxed) => {
            DeviceType::Other
        }
        vk::PhysicalDeviceType::CPU => return None,
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::Discrete,
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::Integrated,
        vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceType::Virtual,
        _ => DeviceType::Other,
    };
    let name = props
        .device_name_as_c_str()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();

    // SAFETY: as above.
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(raw) }.unwrap_or_default();
    let has_extension = |wanted: &std::ffi::CStr| {
        extensions.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|name| name == wanted))
    };
    let has_pci = has_extension(ash::ext::pci_bus_info::NAME);
    let memory_budget = has_extension(ash::ext::memory_budget::NAME);

    // The instance asks for Vulkan 1.2 (`REQUIRED_API`), which is then the version of every
    // device for this process, also of a 1.3 driver: what 1.3 made core comes only through
    // its extension, which such drivers list too (both NVIDIA cards here do).
    let has_size_control = has_extension(ash::ext::subgroup_size_control::NAME);
    let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let has_dot_product = has_extension(ash::khr::shader_integer_dot_product::NAME);
    let has_coop = has_extension(ash::khr::cooperative_matrix::NAME);
    let has_fault = has_extension(ash::ext::device_fault::NAME);
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let has_host_memory = has_extension(ash::ext::external_memory_host::NAME);
    let mut host_properties = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut v12_properties = vk::PhysicalDeviceVulkan12Properties::default();
    // The largest buffer (`maxBufferSize`, VK_KHR_maintenance4 or 1.3) and the largest
    // allocation (`maxMemoryAllocationSize`, 1.1) the driver promises (#257).
    let has_maintenance4 = has_extension(ash::khr::maintenance4::NAME);
    // What tells the architecture of an AMD or an NVIDIA GPU (`gate::architecture`).
    let has_core_properties = has_extension(ash::amd::shader_core_properties::NAME);
    let has_sm_builtins = has_extension(ash::nv::shader_sm_builtins::NAME);
    let mut core_properties = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut sm_builtins = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut maintenance4 = vk::PhysicalDeviceMaintenance4Properties::default();
    {
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut id)
            .push_next(&mut subgroup)
            .push_next(&mut maintenance3);
        if has_maintenance4 {
            props2 = props2.push_next(&mut maintenance4);
        }
        if props.api_version >= REQUIRED_API {
            props2 = props2.push_next(&mut v12_properties);
        }
        if has_host_memory {
            props2 = props2.push_next(&mut host_properties);
        }
        if has_pci {
            props2 = props2.push_next(&mut pci);
        }
        if has_dot_product {
            props2 = props2.push_next(&mut dot);
        }
        if has_size_control {
            props2 = props2.push_next(&mut size_control);
        }
        if has_core_properties {
            props2 = props2.push_next(&mut core_properties);
        }
        if has_sm_builtins {
            props2 = props2.push_next(&mut sm_builtins);
        }
        // SAFETY: the chain holds only structures of properties this device
        // reports (each other one only when its extension is listed).
        unsafe { instance.get_physical_device_properties2(raw, &mut props2) };
    }

    // SAFETY: as above.
    let memory = unsafe { instance.get_physical_device_memory_properties(raw) };
    // The largest device-local heap is the video memory. A second, small one
    // (a window of the first that the CPU can map) is not additional memory.
    let heaps = &memory.memory_heaps[..memory.memory_heap_count as usize];
    let device_heap = heaps
        .iter()
        .enumerate()
        .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, heap)| heap.size)
        .map(|(index, _)| index);

    // SAFETY: as above.
    let families = unsafe { instance.get_physical_device_queue_family_properties(raw) };
    let picks = pick_queues(&families);
    let family = picks.compute.map(|family| family as usize);
    let has_internal_sync = has_extension(INTERNALLY_SYNCHRONIZED_QUEUES);

    let mut unusable = None;
    let mut fail = |reason: String| {
        unusable.get_or_insert(reason);
    };
    let mut coop_supported = false;
    let mut internally_synchronized = false;
    let mut host_query_reset = false;
    let mut device_fault = false;
    let mut full_subgroups = false;
    let mut storage_16bit = false;
    // The width the kernels see, and the one their pipelines require when it is not the
    // device's own.
    let mut lanes = subgroup.subgroup_size;
    let mut required_subgroup = None;
    let mut runs_32 = lanes == 32;
    // The narrowest subgroup a pipeline may run in (`Width::narrowest`).
    let mut narrowest = lanes;
    let mut width_fixed = true;
    let mut max_workgroup_size = props
        .limits
        .max_compute_work_group_invocations
        .min(props.limits.max_compute_work_group_size[0]);
    let facts = DeviceFacts {
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver: if props.api_version >= REQUIRED_API {
            v12_properties.driver_id
        } else {
            vk::DriverId::from_raw(0)
        },
        discrete: device_type == DeviceType::Discrete,
        subgroup_range: has_size_control
            .then_some((size_control.min_subgroup_size, size_control.max_subgroup_size)),
        wavefronts_per_simd: has_core_properties.then_some(core_properties.wavefronts_per_simd),
        warps_per_sm: has_sm_builtins.then_some(sm_builtins.shader_warps_per_sm),
        float8: has_extension(c"VK_EXT_shader_float8"),
        dot_product: has_dot_product.then_some(DotFacts {
            signed: dot.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE,
            mixed: dot.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE,
        }),
        cooperative_matrix: has_coop,
        qualcomm_conversion: has_extension(c"VK_QCOM_cooperative_matrix_conversion"),
    };
    let mut shader_float64 = false;
    let mut shader_float16 = false;
    let mut quantized_unsupported = None;
    let mut no_quantized = |reason: String| {
        quantized_unsupported.get_or_insert(reason);
    };
    if props.api_version < REQUIRED_API {
        fail(format!("it implements Vulkan {}, 1.2 is needed", version_string(props.api_version)));
        no_quantized("the device is not usable at all".into());
    } else {
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut dot_features = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        let mut coop_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut size_features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut internal_features = InternallySynchronizedQueues::new(false);
        let mut features =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut v11).push_next(&mut v12);
        if has_internal_sync {
            features = features.push_next(&mut internal_features);
        }
        if has_size_control {
            features = features.push_next(&mut size_features);
        }
        if has_dot_product {
            features = features.push_next(&mut dot_features);
        }
        if has_coop {
            features = features.push_next(&mut coop_features);
        }
        if has_fault {
            features = features.push_next(&mut fault_features);
        }
        // SAFETY: the device reports Vulkan 1.2, which defines the structures
        // (the others only when their extensions are listed).
        unsafe { instance.get_physical_device_features2(raw, &mut features) };
        let int64 = features.features.shader_int64 == vk::TRUE;
        shader_float64 = features.features.shader_float64 == vk::TRUE;
        let int16 = features.features.shader_int16 == vk::TRUE;
        storage_16bit = v11.storage_buffer16_bit_access == vk::TRUE;
        coop_supported = has_coop && coop_features.cooperative_matrix == vk::TRUE;
        // The vendor's binary dump (`deviceFaultVendorBinary`) is not asked for: nothing decodes
        // it. Qualcomm's own driver is left out (`gate::fault_reports_safe`).
        internally_synchronized = has_internal_sync
            && internal_features.internally_synchronized_queues == vk::TRUE
            && !host_locks(std::env::var("ARES_TEST_VULKAN_QUEUE_LOCKS").ok().as_deref());
        device_fault = has_fault
            && fault_features.device_fault == vk::TRUE
            && gate::fault_reports_safe(&facts);
        let size_controlled = size_features.subgroup_size_control == vk::TRUE
            && size_control.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        full_subgroups = size_features.compute_full_subgroups == vk::TRUE;
        let width = choose_width(
            WidthFacts {
                own: subgroup.subgroup_size,
                range: has_size_control
                    .then_some((size_control.min_subgroup_size, size_control.max_subgroup_size)),
                controlled: size_controlled,
                max_subgroups: size_control.max_compute_workgroup_subgroups,
            },
            forced_subgroup_size(),
        );
        lanes = width.lanes;
        narrowest = width.narrowest;
        required_subgroup = width.required;
        runs_32 = width.runs_32;
        width_fixed = width.fixed;
        if let Some(n) = width.required {
            max_workgroup_size = max_workgroup_size
                .min(n.saturating_mul(size_control.max_compute_workgroup_subgroups));
        }
        if !width.fixed {
            no_quantized(format!(
                "its compiler picks the subgroup width of each pipeline ({} to {} invocations) \
                 and it cannot require 32 or a multiple for every pipeline{}, which the weight \
                 kernels, the layer kernels and attention are written for",
                size_control.min_subgroup_size,
                size_control.max_subgroup_size,
                if size_controlled {
                    format!(
                        " (at most {} subgroups make a workgroup, {LARGEST_WORKGROUP} \
                         invocations are needed)",
                        size_control.max_compute_workgroup_subgroups
                    )
                } else {
                    " (no subgroupSizeControl for compute shaders)".to_owned()
                }
            ));
        }
        if !has_dot_product || dot_features.shader_integer_dot_product != vk::TRUE {
            no_quantized(
                "it lacks shaderIntegerDotProduct (VK_KHR_shader_integer_dot_product)".into(),
            );
        } else if let Some(reason) = gate::integer_dot_broken(&facts) {
            no_quantized(reason.into());
        }
        shader_float16 = v12.shader_float16 == vk::TRUE;
        host_query_reset = v12.host_query_reset == vk::TRUE;
        if v12.vulkan_memory_model != vk::TRUE {
            no_quantized("it lacks vulkanMemoryModel".into());
        }
        if v12.shader_int8 != vk::TRUE || v12.storage_buffer8_bit_access != vk::TRUE {
            no_quantized("it lacks shaderInt8 or storageBuffer8BitAccess".into());
        }
        if !int16 || v11.storage_buffer16_bit_access != vk::TRUE {
            no_quantized("it lacks shaderInt16 or storageBuffer16BitAccess".into());
        }
        if !subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::CLUSTERED)
            || lanes < 32
            || lanes % 32 != 0
        {
            no_quantized(format!(
                "the weight kernels need clustered subgroup operations and subgroups of 32 or 64 \
                 invocations (this device: {lanes}{})",
                if size_controlled {
                    format!(
                        ", {} to {} by request",
                        size_control.min_subgroup_size, size_control.max_subgroup_size
                    )
                } else {
                    String::new()
                }
            ));
        }
        if v12.buffer_device_address != vk::TRUE {
            fail("it lacks bufferDeviceAddress".into());
        }
        if v12.timeline_semaphore != vk::TRUE {
            fail("it lacks timelineSemaphore".into());
        }
        if !int64 {
            fail("it lacks shaderInt64".into());
        }
    }
    if family.is_none() {
        fail("it has no queue family that can compute".into());
    }
    if device_heap.is_none() {
        fail("it reports no device-local memory".into());
    }
    if props.limits.max_push_constants_size < PUSH_CONSTANT_BYTES {
        fail(format!(
            "it allows {} bytes of push constants, {PUSH_CONSTANT_BYTES} are needed",
            props.limits.max_push_constants_size
        ));
    }
    if !subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC)
        || !subgroup.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
    {
        fail("compute shaders cannot use subgroup arithmetic".into());
    }
    if narrowest < MIN_SUBGROUP_SIZE {
        fail(if narrowest == lanes {
            format!(
                "its subgroups have {lanes} invocations, at least {MIN_SUBGROUP_SIZE} are needed"
            )
        } else {
            format!(
                "its compiler may run a pipeline in subgroups of {narrowest} invocations, at least \
                 {MIN_SUBGROUP_SIZE} are needed, and it cannot require a width"
            )
        });
    }

    // The shapes of matrix the tensor cores multiply for a whole subgroup, if the device
    // exposes them through VK_KHR_cooperative_matrix.
    let shapes: Vec<CooperativeMatrix> =
        if coop_supported && !PLAIN.load(std::sync::atomic::Ordering::Relaxed) {
            let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            // SAFETY: the extension is supported and `raw` belongs to the instance.
            unsafe { loader.get_physical_device_cooperative_matrix_properties(raw) }
                .unwrap_or_default()
                .iter()
                .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
                .map(|p| CooperativeMatrix {
                    m: p.m_size,
                    n: p.n_size,
                    k: p.k_size,
                    a: ComponentType::from_raw(p.a_type),
                    b: ComponentType::from_raw(p.b_type),
                    c: ComponentType::from_raw(p.c_type),
                    result: ComponentType::from_raw(p.result_type),
                    saturating: p.saturating_accumulation == vk::TRUE,
                })
                .collect()
        } else {
            Vec::new()
        };
    // Whether the driver and the architecture are ones whose matrices the engine uses; where
    // not, the device has none for the engine's purposes (`gate::matrix_gate`).
    let architecture = gate::architecture(&facts);
    let matrix_gate = match gate::matrix_gate(&facts, architecture, shapes.len()) {
        MatrixGate::Trusted(why) if CHECKED.load(std::sync::atomic::Ordering::Relaxed) => {
            MatrixGate::Checked(format!("{why}; checked at load as the test switch asks"))
        }
        gate => gate,
    };
    let cooperative_matrix =
        if matches!(matrix_gate, MatrixGate::Off(_)) { Vec::new() } else { shapes };
    let sharing = describe_sharing(
        instance,
        raw,
        &has_extension,
        id.driver_uuid,
        has_host_memory.then_some(host_properties.min_imported_host_pointer_alignment),
    );
    let attention_unsupported = quantized_unsupported.clone().or_else(|| {
        (!subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::SHUFFLE))
            .then(|| "the attention kernels need shuffles within a subgroup".to_owned())
    });
    let sampler_unsupported = sampler_requirements(
        shader_float64,
        props.limits.max_compute_shared_memory_size,
        props
            .limits
            .max_compute_work_group_invocations
            .min(props.limits.max_compute_work_group_size[0]),
    );
    let device_heap = device_heap.unwrap_or(0);
    let family_index = family.unwrap_or(0);
    let driver_id =
        if props.api_version >= REQUIRED_API { v12_properties.driver_id.as_raw() } else { 0 };
    let info = DeviceInfo {
        ordinal: 0,
        name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type,
        api_version: unpack_version(props.api_version),
        driver_version: props.driver_version,
        total_memory: heaps.get(device_heap).map_or(0, |heap| heap.size),
        pci: has_pci.then_some(PciAddress {
            domain: pci.pci_domain,
            bus: pci.pci_bus,
            device: pci.pci_device,
            function: pci.pci_function,
        }),
        uuid: id.device_uuid,
        luid: (id.device_luid_valid == vk::TRUE).then_some(id.device_luid),
        driver_id,
        storage_16bit,
        subgroup_size: lanes,
        cooperative_matrix,
        transfer_queue: picks.transfer,
        integer_dot_product: has_dot_product
            && dot.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE
            && dot.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
            && gate::integer_dot_broken(&facts).is_none(),
    };
    Some(Physical {
        raw,
        info,
        memory,
        device_heap,
        queue_family: family.map_or(u32::MAX, |f| f as u32),
        timestamp_valid_bits: families.get(family_index).map_or(0, |f| f.timestamp_valid_bits),
        transfer_timestamp_bits: picks
            .transfer
            .and_then(|t| families.get(t.family as usize))
            .map_or(0, |f| f.timestamp_valid_bits),
        transfer_resets_queries: picks
            .transfer
            .and_then(|t| families.get(t.family as usize))
            .is_some_and(|f| {
                f.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
            }),
        host_query_reset,
        internally_synchronized,
        timestamp_period: props.limits.timestamp_period,
        max_work_group_count: props.limits.max_compute_work_group_count,
        memory_budget,
        unusable,
        matrix_gate,
        architecture,
        device_fault,
        attention_unsupported,
        sampler_unsupported,
        shader_float64,
        shader_float16,
        denorm_preserve_f16: v12_properties.shader_denorm_preserve_float16 == vk::TRUE,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        max_buffer_size: max_buffer_size(
            has_maintenance4.then_some(maintenance4.max_buffer_size),
            maintenance3.max_memory_allocation_size,
        )
        .min(test_max_buffer(std::env::var("ARES_TEST_VULKAN_MAX_BUFFER").ok().as_deref())),
        unified_memory: device_type == DeviceType::Integrated,
        max_workgroup_size,
        quantized_unsupported,
        extensions: extensions
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok())
            .map(|name| name.to_string_lossy().into_owned())
            .collect(),
        host_rule: host_rule(
            driver_id,
            sharing.host_pointer,
            std::env::var("ARES_TEST_VULKAN_HOST_PAGES").ok().as_deref(),
        ),
        max_allocations: props.limits.max_memory_allocation_count,
        can_import_host: sharing.host_pointer,
        sharing,
        required_subgroup,
        width_fixed,
        runs_32,
        full_subgroups,
    })
}

/// The most bytes of one buffer the engine makes on a device: `maxBufferSize` where the driver
/// reports it (VK_KHR_maintenance4), and never more than `maxMemoryAllocationSize`, since every
/// buffer is an allocation of its own. Mesa's ANV reports 4 GiB of buffer on an iGPU of 46 GiB
/// (#257); a buffer beyond it is outside what the driver promises, so it is refused by name and
/// an arena that is larger is cut into buffers (`ares_gpu::Arena`).
pub(crate) fn max_buffer_size(max_buffer: Option<u64>, max_allocation: u64) -> u64 {
    let allocation = if max_allocation == 0 { u64::MAX } else { max_allocation };
    max_buffer.filter(|b| *b > 0).unwrap_or(u64::MAX).min(allocation)
}

/// A switch for tests (`ARES_TEST_VULKAN_MAX_BUFFER`, bytes): every device makes no buffer
/// larger, as if its driver said so, so that a card with a large `maxBufferSize` (NVIDIA's 1 TiB)
/// runs the paths of a device with a small one (AMD's RADV and Intel's ANV, 4 GiB; #257, #322).
/// Unset, or not a number of bytes: no limit of its own.
fn test_max_buffer(value: Option<&str>) -> u64 {
    value.and_then(|text| text.trim().parse::<u64>().ok()).filter(|b| *b > 0).unwrap_or(u64::MAX)
}

/// What the device can export and import, read from the loader's capability
/// queries.
fn describe_sharing(
    instance: &ash::Instance,
    raw: vk::PhysicalDevice,
    has_extension: &dyn Fn(&std::ffi::CStr) -> bool,
    driver_uuid: [u8; 16],
    host_alignment: Option<u64>,
) -> Sharing {
    let buffer = |handle: vk::ExternalMemoryHandleTypeFlags,
                  wanted: vk::ExternalMemoryFeatureFlags| {
        let info =
            vk::PhysicalDeviceExternalBufferInfo::default().usage(BUFFER_USAGE).handle_type(handle);
        let mut props = vk::ExternalBufferProperties::default();
        // SAFETY: `raw` belongs to the instance; the query only writes `props`.
        unsafe { instance.get_physical_device_external_buffer_properties(raw, &info, &mut props) };
        props.external_memory_properties.external_memory_features.contains(wanted)
    };
    let both =
        vk::ExternalMemoryFeatureFlags::EXPORTABLE | vk::ExternalMemoryFeatureFlags::IMPORTABLE;
    let fd = has_extension(ash::khr::external_memory_fd::NAME);
    let mut timeline =
        vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let semaphore_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
        .push_next(&mut timeline);
    let mut semaphore = vk::ExternalSemaphoreProperties::default();
    // SAFETY: as above.
    unsafe {
        instance.get_physical_device_external_semaphore_properties(
            raw,
            &semaphore_info,
            &mut semaphore,
        )
    };
    Sharing {
        opaque_fd: fd && buffer(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD, both),
        dma_buf: fd
            && has_extension(ash::ext::external_memory_dma_buf::NAME)
            && buffer(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, both),
        host_pointer: host_alignment.is_some()
            && buffer(
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                vk::ExternalMemoryFeatureFlags::IMPORTABLE,
            ),
        host_alignment: host_alignment.unwrap_or(0),
        timeline_fd: has_extension(ash::khr::external_semaphore_fd::NAME)
            && semaphore.external_semaphore_features.contains(
                vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                    | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE,
            ),
        driver_uuid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_test_switch_lowers_the_largest_buffer_only_when_it_names_bytes() {
        assert_eq!(test_max_buffer(Some("4294967292")), 4_294_967_292);
        assert_eq!(test_max_buffer(Some(" 1024\n")), 1024);
        for unset in [None, Some(""), Some("4G"), Some("0")] {
            assert_eq!(test_max_buffer(unset), u64::MAX, "{unset:?}");
        }
    }

    #[test]
    fn the_host_rule_is_the_drivers_and_the_switch_overrides_it() {
        use AllocateWhy::*;
        // AMD's three drivers take only memory the driver allocates, imports or not.
        for id in [1, 2, 3] {
            assert_eq!(host_rule(id, true, None), HostRule::Allocate(AmdDriver(id)), "{id}");
        }
        // NVIDIA's driver (4) imports.
        assert_eq!(host_rule(4, true, None), HostRule::Import);
        // The switch forces the driver's memory anywhere, and imports where they can be made.
        assert_eq!(host_rule(4, true, Some("allocated")), HostRule::Allocate(TestSwitch));
        assert_eq!(host_rule(3, true, Some("allocated")), HostRule::Allocate(TestSwitch));
        assert_eq!(host_rule(3, true, Some("imported")), HostRule::Import);
        // A device that cannot import cannot be made to.
        assert_eq!(host_rule(3, false, Some("imported")), HostRule::Allocate(AmdDriver(3)));
        assert_eq!(host_rule(4, false, Some("imported")), HostRule::Allocate(NoImport));
        assert_eq!(host_rule(5, false, None), HostRule::Allocate(NoImport));
        // Any other value is as unset.
        for other in [Some("bogus"), Some(""), Some("ALLOCATED")] {
            assert_eq!(host_rule(4, true, other), HostRule::Import, "{other:?}");
            assert_eq!(host_rule(3, true, other), HostRule::Allocate(AmdDriver(3)), "{other:?}");
        }
        assert_eq!(host_rule(4, true, Some(" allocated\n")), HostRule::Allocate(TestSwitch));
    }

    #[test]
    fn the_host_rule_names_its_reason() {
        use AllocateWhy::*;
        assert!(HostRule::Allocate(AmdDriver(3)).to_string().contains("driver id 3"));
        assert!(HostRule::Allocate(NoImport).to_string().contains("VK_EXT_external_memory_host"));
        assert!(HostRule::Allocate(TestSwitch).to_string().contains("ARES_TEST_VULKAN_HOST_PAGES"));
        assert!(HostRule::Import.to_string().contains("imported in place"));
    }

    fn facts(own: u32, range: Option<(u32, u32)>) -> WidthFacts {
        WidthFacts { own, range, controlled: range.is_some(), max_subgroups: 64 }
    }

    #[test]
    fn a_device_of_one_width_keeps_its_pipelines_as_they_were() {
        // NVIDIA: 32 only. Nothing is required, the tile kernels run.
        let width = choose_width(facts(32, Some((32, 32))), None);
        assert_eq!(
            width,
            Width { lanes: 32, required: None, fixed: true, runs_32: true, narrowest: 32 }
        );
        // Without the extension the reported width is all there is.
        let width = choose_width(facts(32, None), None);
        assert_eq!((width.lanes, width.required, width.fixed), (32, None, true));
    }

    #[test]
    fn a_device_that_picks_widths_requires_its_own_on_every_pipeline() {
        // Intel (Mesa ANV, Rocket Lake): reports 32, compiles SIMD8, 16 or 32 per shader.
        let width = choose_width(facts(32, Some((8, 32))), None);
        assert_eq!(
            width,
            Width { lanes: 32, required: Some(32), fixed: true, runs_32: true, narrowest: 32 }
        );
        // AMD RDNA: 64 by default, 32 by request. Its own is kept, and required.
        let width = choose_width(facts(64, Some((32, 64))), None);
        assert_eq!(
            (width.lanes, width.required, width.fixed, width.runs_32),
            (64, Some(64), true, true)
        );
        // One that reports 16 of 8 to 32 runs 32.
        let width = choose_width(facts(16, Some((8, 32))), None);
        assert_eq!((width.lanes, width.required, width.fixed), (32, Some(32), true));
        // A processor device of 4 to 8: 32 is out of reach, its own 8 is required (the kernels
        // that take any width run; the weight kernels are refused for the width).
        let width = choose_width(facts(8, Some((4, 8))), None);
        assert_eq!(
            width,
            Width { lanes: 8, required: Some(8), fixed: true, runs_32: false, narrowest: 8 }
        );
    }

    #[test]
    fn a_device_that_picks_widths_and_can_require_none_is_not_fixed() {
        // No control for compute shaders.
        let mut uncontrolled = facts(32, Some((8, 32)));
        uncontrolled.controlled = false;
        let width = choose_width(uncontrolled, None);
        assert_eq!(
            width,
            Width { lanes: 32, required: None, fixed: false, runs_32: false, narrowest: 8 }
        );
        // Too few subgroups of 32 to make a workgroup of 256.
        let mut few = facts(32, Some((8, 32)));
        few.max_subgroups = 4;
        let width = choose_width(few, None);
        assert_eq!((width.required, width.fixed, width.runs_32), (None, false, false));
    }

    #[test]
    fn a_device_whose_own_width_is_not_a_multiple_of_32_requires_32_where_it_can() {
        let width = choose_width(facts(16, Some((16, 16))), None);
        assert_eq!((width.lanes, width.required, width.runs_32), (16, None, false));
        let width = choose_width(facts(8, None), None);
        assert_eq!((width.lanes, width.required, width.fixed), (8, None, true));
    }

    #[test]
    fn a_forced_width_is_required_where_the_device_allows_it() {
        // The test switch on a device that picks widths: required even where it is its own.
        let width = choose_width(facts(32, Some((8, 32))), Some(32));
        assert_eq!((width.lanes, width.required), (32, Some(32)));
        let width = choose_width(facts(32, Some((8, 32))), Some(16));
        assert_eq!(
            width,
            Width { lanes: 16, required: Some(16), fixed: true, runs_32: true, narrowest: 16 }
        );
        let width = choose_width(facts(32, Some((8, 32))), Some(64));
        assert_eq!((width.lanes, width.required, width.fixed), (32, None, false));
        // On NVIDIA only 32 can be asked for: it is then required (the path of a required width
        // runs there), and nothing else changes.
        let width = choose_width(facts(32, Some((32, 32))), Some(32));
        assert_eq!(
            width,
            Width { lanes: 32, required: Some(32), fixed: true, runs_32: true, narrowest: 32 }
        );
        assert_eq!(choose_width(facts(32, Some((32, 32))), None).required, None);
        let width = choose_width(facts(32, Some((32, 32))), Some(16));
        assert_eq!((width.lanes, width.required, width.fixed), (32, None, true));
    }

    #[test]
    fn a_device_without_double_precision_is_refused_with_the_reason() {
        let reason = sampler_requirements(false, 49152, 1024).expect("refused");
        assert!(reason.contains("shaderFloat64"), "{reason}");
    }

    #[test]
    fn a_device_with_too_little_shared_memory_or_too_small_workgroups_is_refused() {
        let reason = sampler_requirements(true, 16384, 1024).expect("refused");
        assert!(reason.contains("16384") && reason.contains("shared memory"), "{reason}");
        let reason = sampler_requirements(true, 49152, 128).expect("refused");
        assert!(reason.contains("128 invocations"), "{reason}");
    }

    #[test]
    fn a_device_that_has_what_the_sampler_needs_is_accepted() {
        assert_eq!(sampler_requirements(true, SAMPLER_SHARED_BYTES, SAMPLER_WORKGROUP), None);
        assert_eq!(sampler_requirements(true, 65536, 1024), None);
    }
    /// One family as `vkGetPhysicalDeviceQueueFamilyProperties` lists it.
    fn family(flags: vk::QueueFlags, queues: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties::default().queue_flags(flags).queue_count(queues)
    }

    const GRAPHICS: vk::QueueFlags = vk::QueueFlags::GRAPHICS;
    const COMPUTE: vk::QueueFlags = vk::QueueFlags::COMPUTE;
    const TRANSFER: vk::QueueFlags = vk::QueueFlags::TRANSFER;
    const SPARSE: vk::QueueFlags = vk::QueueFlags::SPARSE_BINDING;

    fn transfer(family: u32, index: u32, dedicated: bool) -> Option<TransferQueueInfo> {
        Some(TransferQueueInfo { family, index, dedicated })
    }

    /// The families of the RTX 4070 and the RTX 3060 (`vulkaninfo`, driver 620.85): a family that
    /// draws, a family of two queues that only copies, a family that only computes, and three
    /// of copies with video coding or optical flow.
    fn nvidia_families() -> Vec<vk::QueueFamilyProperties> {
        vec![
            family(GRAPHICS | COMPUTE | TRANSFER | SPARSE, 16),
            family(TRANSFER | SPARSE, 2),
            family(COMPUTE | TRANSFER | SPARSE, 8),
            family(TRANSFER | SPARSE | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
            family(TRANSFER | SPARSE | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
            family(TRANSFER | SPARSE | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
        ]
    }

    #[test]
    fn nvidia_computes_on_its_compute_only_family_and_copies_on_the_one_that_only_copies() {
        let picks = pick_queues(&nvidia_families());
        // Not the family that draws, and not the three of video coding and optical flow.
        assert_eq!(picks.compute, Some(2));
        assert_eq!(picks.transfer, transfer(1, 0, true));
    }

    #[test]
    fn a_family_of_video_coding_or_optical_flow_is_no_queue_for_copies() {
        // Only the compute family and the three that code video or flow: no queue to copy on,
        // the compute family has one queue.
        let mut families = nvidia_families();
        let _ = families.remove(1);
        let _ = families.remove(0);
        families[0].queue_count = 1;
        let picks = pick_queues(&families);
        assert_eq!((picks.compute, picks.transfer), (Some(0), None));
        // With two queues in it, the second is the copy queue.
        families[0].queue_count = 2;
        assert_eq!(pick_queues(&families).transfer, transfer(0, 1, false));
    }

    #[test]
    fn the_family_with_the_fewest_other_capabilities_is_the_copy_queue() {
        // RADV with a copy engine (SDMA): graphics and compute in one family, copies and
        // sparse binding in another; and a family with a few more capabilities before it.
        let families = [
            family(GRAPHICS | COMPUTE | TRANSFER | SPARSE, 1),
            family(TRANSFER | SPARSE | vk::QueueFlags::PROTECTED, 2),
            family(TRANSFER, 2),
            family(COMPUTE | TRANSFER, 4),
        ];
        let picks = pick_queues(&families);
        // The compute family is the first that cannot draw.
        assert_eq!(picks.compute, Some(3));
        assert_eq!(picks.transfer, transfer(2, 0, true));
        // With equal counts of capabilities, the first family.
        let families = [
            family(GRAPHICS | COMPUTE | TRANSFER, 1),
            family(TRANSFER | SPARSE, 1),
            family(TRANSFER | vk::QueueFlags::PROTECTED, 1),
        ];
        assert_eq!(pick_queues(&families).transfer, transfer(1, 0, true));
    }

    #[test]
    fn a_device_with_one_family_of_one_queue_copies_on_its_compute_queue() {
        // Intel's iGPUs: everything in one family of one queue.
        let picks = pick_queues(&[family(GRAPHICS | COMPUTE | TRANSFER | SPARSE, 1)]);
        assert_eq!((picks.compute, picks.transfer), (Some(0), None));
    }

    #[test]
    fn a_compute_family_of_two_queues_gives_its_second_to_the_copies() {
        let picks = pick_queues(&[family(GRAPHICS | COMPUTE | TRANSFER, 2)]);
        assert_eq!((picks.compute, picks.transfer), (Some(0), transfer(0, 1, false)));
        // A family of its own wins over the second queue.
        let picks = pick_queues(&[family(COMPUTE | TRANSFER, 4), family(TRANSFER, 1)]);
        assert_eq!((picks.compute, picks.transfer), (Some(0), transfer(1, 0, true)));
        // A family of no queues is none.
        let picks = pick_queues(&[family(COMPUTE | TRANSFER, 1), family(TRANSFER, 0)]);
        assert_eq!(picks.transfer, None);
    }

    #[test]
    fn a_device_that_cannot_compute_has_no_queues_to_pick() {
        let picks = pick_queues(&[family(TRANSFER, 2), family(GRAPHICS | TRANSFER, 1)]);
        assert_eq!((picks.compute, picks.transfer), (None, None));
        assert_eq!(pick_queues(&[]), QueuePicks { compute: None, transfer: None });
    }

    #[test]
    fn the_features_structure_of_the_extension_is_chained_like_ash_s() {
        let mut features = InternallySynchronizedQueues::new(false);
        assert_eq!(features.s_type.as_raw(), 1_000_504_000);
        let mut chain = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
        assert!(!chain.p_next.is_null());
        // The structure `ash` knows chains in front of it, and the raw one stays in the list.
        let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        chain = chain.push_next(&mut fault);
        // SAFETY: the chain holds the two structures above, alive in this frame.
        let types: Vec<vk::StructureType> = unsafe {
            let mut types = Vec::new();
            let mut at = chain.p_next.cast::<vk::BaseOutStructure>();
            while !at.is_null() {
                types.push((*at).s_type);
                at = (*at).p_next;
            }
            types
        };
        assert_eq!(types.len(), 2);
        assert_eq!(types[1].as_raw(), 1_000_504_000);
        assert_eq!(INTERNALLY_SYNCHRONIZED_QUEUE.as_raw(), 4);
    }

    #[test]
    fn buffers_are_shared_by_the_families_of_both_queues_where_they_differ() {
        // A copy family of its own: both are named, once each.
        let own = transfer(1, 0, true);
        assert_eq!(shared_families(2, own), Some([2, 1]));
        // The second queue of the compute family, or none: one family uses every buffer.
        assert_eq!(shared_families(0, transfer(0, 1, false)), None);
        assert_eq!(shared_families(0, None), None);
        // The create info says so, and is left as it was where one family has them all.
        let shared = Some([2, 1]);
        let info = shared_by(vk::BufferCreateInfo::default().size(16), &shared);
        assert_eq!(info.sharing_mode, vk::SharingMode::CONCURRENT);
        assert_eq!(info.queue_family_index_count, 2);
        // SAFETY: the pointer is to the two families in `shared`, alive here.
        let named = unsafe { std::slice::from_raw_parts(info.p_queue_family_indices, 2) };
        assert_eq!(named, [2, 1]);
        let one = None;
        let info = shared_by(vk::BufferCreateInfo::default().size(16), &one);
        assert_eq!(info.sharing_mode, vk::SharingMode::EXCLUSIVE);
        assert_eq!(info.queue_family_index_count, 0);
    }

    #[test]
    fn the_test_switch_turns_the_extension_off_only_by_its_word() {
        assert!(host_locks(Some("host")));
        assert!(host_locks(Some(" host\n")));
        for other in [None, Some(""), Some("HOST"), Some("1"), Some("off")] {
            assert!(!host_locks(other), "{other:?}");
        }
    }
}
