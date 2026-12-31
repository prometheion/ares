//! Shader modules, the compute pipelines made from them, and launches.
//!
//! A kernel here is a pipeline with no descriptor sets: its inputs are the
//! push constants of the launch, which carry buffer addresses and sizes. That
//! is what lets a launch be "bind (if different), push, dispatch" with nothing
//! to allocate, write or update per launch.

use std::ffi::CString;
use std::sync::Arc;

use ares_core::Activation;
use ash::vk;

use crate::device::Device;
use crate::error::{Check, Error, Result};
use crate::instance::PUSH_CONSTANT_BYTES;
use crate::memory::DevicePtr;
use crate::stream::Stream;

/// The subgroup width a module's pipelines require.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lanes {
    /// The width of the device's kernels (`Physical::required_subgroup`), where one is required.
    Device,
    /// Exactly 32 (the tile kernels of cooperative matrices, [`Module::load_32`]).
    Exactly32,
    /// None: the compiler picks, for kernels that use no subgroup operation and whose speed
    /// depends on the registers a lane has (Intel's compiler gives a lane of 8 four times the
    /// registers of a lane of 32), [`Lazy::new_any`].
    Any,
    /// The widest narrower than 32 at which the compiler spills nothing, for a kernel that has
    /// the narrow form alone (`shaders/warp.glsl`), [`Lazy::new_narrow`].
    Narrow,
}

struct ModuleInner {
    device: Device,
    raw: vk::ShaderModule,
    /// The entry points the SPIR-V declares.
    entries: Vec<String>,
    /// Whether its kernels are written for subgroups of exactly 32 ([`Module::load_32`]).
    lanes: Lanes,
    /// The invocations of its workgroup along x, as the SPIR-V declares them.
    workgroup: Workgroup,
    /// The shader's name, for a profile: the crate's name of the image, else `shader`.
    name: Arc<str>,
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        // SAFETY: pipelines made from the module keep it alive through their
        // own handle, and a shader module is not needed once they exist; it
        // is destroyed once.
        unsafe { self.device.raw().destroy_shader_module(self.raw, None) };
    }
}

/// Compiled kernels (SPIR-V) loaded on one device.
#[derive(Clone)]
pub struct Module(Arc<ModuleInner>);

impl std::fmt::Debug for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Module({:?} on {:?})", self.0.entries, self.0.device)
    }
}

const SPIRV_MAGIC: u32 = 0x0723_0203;

/// The 32-bit words of a SPIR-V binary, checked for size and magic number.
pub(crate) fn spirv_words(bytes: &[u8]) -> Result<Vec<u32>> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(Error::invalid(
            "SPIR-V",
            format!("{} bytes are not a SPIR-V binary (a multiple of 4, at least 20)", bytes.len()),
        ));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let words: Vec<u32> = chunks.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
    if words[0] != SPIRV_MAGIC {
        return Err(Error::invalid("SPIR-V", format!("bad magic number {:#x}", words[0])));
    }
    Ok(words)
}

/// The names of the entry points a SPIR-V binary declares (`OpEntryPoint`).
pub(crate) fn entry_points(words: &[u32]) -> Result<Vec<String>> {
    const OP_ENTRY_POINT: u32 = 15;
    let mut names = Vec::new();
    // The header is five words; instructions follow, each starting with its
    // word count in the high half and its opcode in the low half.
    let mut at = 5;
    while at < words.len() {
        let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if count == 0 || at + count > words.len() {
            return Err(Error::invalid("SPIR-V", format!("a broken instruction at word {at}")));
        }
        if opcode == OP_ENTRY_POINT && count >= 4 {
            // Operands: execution model, entry point id, then the name as a
            // NUL-terminated string packed little-endian into words.
            let bytes: Vec<u8> =
                words[at + 3..at + count].iter().flat_map(|w| w.to_le_bytes()).collect();
            let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
            names.push(String::from_utf8_lossy(&bytes[..end]).into_owned());
        }
        at += count;
    }
    Ok(names)
}

/// The invocations of a module's workgroup along x: a number of the SPIR-V, or a
/// specialization constant (`local_size_x_id`) with its default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Workgroup {
    Fixed(u32),
    Constant {
        id: u32,
        default: u32,
    },
    /// Not found, or not one of these forms: nothing is assumed of it.
    Unknown,
}

impl Workgroup {
    /// The invocations along x of a pipeline made with these specialization constants.
    pub(crate) fn width(self, constants: &[(u32, u32)]) -> Option<u32> {
        match self {
            Self::Fixed(n) => Some(n),
            Self::Constant { id, default } => Some(
                constants
                    .iter()
                    .find(|(given, _)| *given == id)
                    .map_or(default, |(_, value)| *value),
            ),
            Self::Unknown => None,
        }
    }
}

/// The workgroup of a SPIR-V module along x: the first constituent of the `WorkgroupSize`
/// built-in where the module has one (that is what `local_size_x_id` makes, and it wins over
/// the execution modes), else the `LocalSizeId` or `LocalSize` execution mode.
pub(crate) fn workgroup(words: &[u32]) -> Workgroup {
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const OP_DECORATE: u32 = 71;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const MODE_LOCAL_SIZE: u32 = 17;
    const MODE_LOCAL_SIZE_ID: u32 = 38;
    const DECORATION_SPEC_ID: u32 = 1;
    const DECORATION_BUILT_IN: u32 = 11;
    const BUILT_IN_WORKGROUP_SIZE: u32 = 25;

    let mut instructions = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if count == 0 || at + count > words.len() {
            return Workgroup::Unknown;
        }
        instructions.push((opcode, &words[at + 1..at + count]));
        at += count;
    }
    let decorated = |wanted: u32, value: Option<u32>| {
        instructions.iter().find_map(|(opcode, operands)| {
            (*opcode == OP_DECORATE
                && operands.len() >= 2
                && operands[1] == wanted
                && value.is_none_or(|v| operands.get(2) == Some(&v)))
            .then_some(operands)
        })
    };
    // A scalar constant by its result id: a number, or a specialization constant.
    let scalar = |id: u32| {
        instructions.iter().find_map(|(opcode, operands)| match *opcode {
            OP_CONSTANT if operands.len() == 3 && operands[1] == id => {
                Some(Workgroup::Fixed(operands[2]))
            }
            OP_SPEC_CONSTANT if operands.len() == 3 && operands[1] == id => {
                let spec = instructions.iter().find_map(|(opcode, decoration)| {
                    (*opcode == OP_DECORATE
                        && decoration.len() == 3
                        && decoration[0] == id
                        && decoration[1] == DECORATION_SPEC_ID)
                        .then(|| decoration[2])
                });
                Some(spec.map_or(Workgroup::Fixed(operands[2]), |spec| Workgroup::Constant {
                    id: spec,
                    default: operands[2],
                }))
            }
            _ => None,
        })
    };
    if let Some(decoration) = decorated(DECORATION_BUILT_IN, Some(BUILT_IN_WORKGROUP_SIZE)) {
        let target = decoration[0];
        return instructions
            .iter()
            .find_map(|(opcode, operands)| {
                ((*opcode == OP_CONSTANT_COMPOSITE || *opcode == OP_SPEC_CONSTANT_COMPOSITE)
                    && operands.len() >= 3
                    && operands[1] == target)
                    .then(|| scalar(operands[2]))
                    .flatten()
            })
            .unwrap_or(Workgroup::Unknown);
    }
    for (opcode, operands) in &instructions {
        match *opcode {
            OP_EXECUTION_MODE_ID if operands.len() >= 3 && operands[1] == MODE_LOCAL_SIZE_ID => {
                return scalar(operands[2]).unwrap_or(Workgroup::Unknown);
            }
            OP_EXECUTION_MODE if operands.len() >= 3 && operands[1] == MODE_LOCAL_SIZE => {
                return Workgroup::Fixed(operands[2]);
            }
            _ => {}
        }
    }
    Workgroup::Unknown
}

/// The specialization constant that takes the width of a narrow warp (`shaders/warp.glsl`).
const WARP_CONSTANT: u32 = 100;

/// A shader in its two forms: `wide`, whose warps are 32 lanes, and `narrow`, whose warps are as
/// wide as the pipeline's subgroups, 16 or 8 (`shaders/warp.glsl`; `None` for a shader without
/// one).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Forms {
    pub(crate) wide: &'static [u8],
    pub(crate) narrow: Option<&'static [u8]>,
}

/// The kernel of `forms` on `device`, in warps of 32 or narrower.
///
/// It is made in warps of 32 first, as on every device. Where the driver's compiler says that it
/// spilled registers there and the device can require narrower subgroups (Intel's,
/// `Physical::narrow_widths`), it is made in warps of 16 and then of 8 until it spills none, and
/// the form that spills least is kept: a lane of a subgroup half as wide has twice the registers.
/// A device without such widths makes the wide form and nothing else.
///
/// `like` is a kernel whose warps this one takes without a choice of its own.
pub(crate) fn warped(
    device: &Device,
    forms: Forms,
    constants: &[(u32, u32)],
    like: Option<&Function>,
) -> Result<Function> {
    let physical = device.physical();
    let wide = || Module::load(device, forms.wide)?.pipeline("main", constants, Warp::Wide);
    let Some(narrow) = forms.narrow.filter(|_| !physical.narrow_widths.is_empty()) else {
        return wide().map(|(function, _)| function);
    };
    let narrow = Module::load(device, narrow)?;
    match like.map(|function| function.0.warp_lanes) {
        Some(32) => return wide().map(|(function, _)| function),
        Some(lanes) => {
            return narrow.pipeline("main", constants, Warp::Narrow(lanes)).map(|(f, _)| f);
        }
        None => {}
    }
    if let Some(lanes) = physical.forced_warp {
        return narrow.pipeline("main", constants, Warp::Narrow(lanes)).map(|(f, _)| f);
    }
    let (mut best, spills) = wide()?;
    // A driver that does not say what it spilled: the width of every other kernel stays.
    let mut least = spills.unwrap_or(0);
    for &lanes in &physical.narrow_widths {
        if least == 0 {
            break;
        }
        let (function, spills) = narrow.pipeline("main", constants, Warp::Narrow(lanes))?;
        let spills = spills.unwrap_or(0);
        if spills < least {
            (best, least) = (function, spills);
        }
    }
    Ok(best)
}

/// The kernel of a shader that has the narrow form alone, in warps of the widest of the device's
/// narrow widths at which it spills no register, or the fewest.
fn narrowed(device: &Device, image: &[u8], constants: &[(u32, u32)]) -> Result<Function> {
    let physical = device.physical();
    let module = Module::load(device, image)?;
    let widths = match physical.forced_warp {
        Some(lanes) => vec![lanes],
        None => physical.narrow_widths.clone(),
    };
    let mut best: Option<(Function, u64)> = None;
    for lanes in widths {
        let (function, spills) = module.pipeline("main", constants, Warp::Narrow(lanes))?;
        let spills = spills.unwrap_or(0);
        if best.as_ref().is_none_or(|(_, least)| spills < *least) {
            best = Some((function, spills));
        }
        if spills == 0 {
            break;
        }
    }
    best.map(|(function, _)| function).ok_or_else(|| Error::Unsupported {
        device: physical.info.name.clone(),
        reason: "it runs no subgroups narrower than 32".into(),
    })
}

/// The warps a pipeline is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Warp {
    /// 32 lanes, in the subgroups the module's pipelines require ([`Lanes`]).
    Wide,
    /// A subgroup of so many lanes each.
    Narrow(u32),
}

impl Module {
    /// Loads a SPIR-V binary. Its kernels must follow the conventions of
    /// `shaders/common.glsl`: no descriptor sets, at most 128 bytes of push
    /// constants.
    pub fn load(device: &Device, spirv: &[u8]) -> Result<Self> {
        Self::load_with(device, spirv, Lanes::Device)
    }

    /// Like [`Module::load`], for kernels written for subgroups of exactly 32 invocations
    /// (the tile kernels of cooperative matrices): their pipelines require 32 where the
    /// device's kernels run at another width, and are refused by name where it cannot run 32.
    pub(crate) fn load_32(device: &Device, spirv: &[u8]) -> Result<Self> {
        Self::load_with(device, spirv, Lanes::Exactly32)
    }

    fn load_with(device: &Device, spirv: &[u8], lanes: Lanes) -> Result<Self> {
        let words = spirv_words(spirv)?;
        let entries = entry_points(&words)?;
        let workgroup = workgroup(&words);
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the device is alive and `words` is a SPIR-V binary of the
        // length it declares; the driver copies it.
        let raw = unsafe { device.raw().create_shader_module(&info, None) }
            .check("vkCreateShaderModule")?;
        let name = crate::weights::image_name(spirv).unwrap_or_else(|| "shader".to_owned());
        Ok(Self(Arc::new(ModuleInner {
            device: device.clone(),
            raw,
            entries,
            lanes,
            workgroup,
            name: Arc::from(name),
        })))
    }

    /// The kernel with entry point `name`. The returned handle keeps the module
    /// loaded. Making the pipeline compiles the shader for the GPU, which takes
    /// milliseconds: do it at load, not per launch.
    pub fn function(&self, name: &str) -> Result<Function> {
        self.function_with(name, &[])
    }

    /// Like [`function`](Self::function), with values for the shader's
    /// specialization constants as `(constant id, value)`. Every combination
    /// is its own pipeline.
    pub fn function_with(&self, name: &str, constants: &[(u32, u32)]) -> Result<Function> {
        self.pipeline(name, constants, Warp::Wide).map(|(function, _)| function)
    }

    /// The subgroup width the module's pipelines require: the device's
    /// (`Physical::required_subgroup`), 32 for a module of exactly 32 where the other
    /// pipelines run at another width or at a width the compiler picks, none for one of any
    /// width.
    fn required_width(&self, name: &str) -> Result<Option<u32>> {
        let physical = self.0.device.physical();
        match self.0.lanes {
            Lanes::Any => Ok(None),
            Lanes::Exactly32 if physical.tiles_require_32() => {
                if !physical.runs_32 {
                    return Err(Error::Unsupported {
                        device: physical.info.name.clone(),
                        reason: format!(
                            "{name} needs subgroups of exactly 32 invocations, which it cannot \
                             require (its width: {})",
                            physical.info.subgroup_size
                        ),
                    });
                }
                Ok(Some(32))
            }
            _ => Ok(physical.required_subgroup),
        }
    }

    /// Makes one pipeline, and says how many registers its compiler spilled, where the device
    /// is opened to tell (`Physical::narrow_widths`).
    fn pipeline(
        &self,
        name: &str,
        constants: &[(u32, u32)],
        warp: Warp,
    ) -> Result<(Function, Option<u64>)> {
        if !self.0.entries.iter().any(|entry| entry == name) {
            return Err(Error::NoSuchKernel(name.to_owned()));
        }
        let device = &self.0.device;
        let physical = device.physical();
        let mut constants = constants.to_vec();
        let required = match warp {
            Warp::Wide => self.required_width(name)?,
            Warp::Narrow(lanes) => {
                constants.push((WARP_CONSTANT, lanes));
                Some(lanes)
            }
        };
        let constants = &constants[..];
        let c_name = CString::new(name).map_err(|_| Error::NoSuchKernel(name.to_owned()))?;
        let entries: Vec<vk::SpecializationMapEntry> = constants
            .iter()
            .enumerate()
            .map(|(i, (id, _))| vk::SpecializationMapEntry {
                constant_id: *id,
                offset: (i * 4) as u32,
                size: 4,
            })
            .collect();
        let data: Vec<u8> = constants.iter().flat_map(|(_, value)| value.to_le_bytes()).collect();
        let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.0.raw)
            .name(&c_name)
            .specialization_info(&specialization);
        // Every subgroup of a workgroup is asked to be full where the device can promise it and
        // the workgroup is a multiple of the width (every kernel's is a multiple of 32,
        // `tests::every_kernel_has_a_workgroup_of_whole_warps`): a device that picks widths would
        // otherwise be free to leave lanes of a subgroup out.
        let mut width = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(required.unwrap_or(0));
        if let Some(lanes) = required {
            stage = stage.push_next(&mut width);
            let whole = self.0.workgroup.width(constants).is_some_and(|x| x.is_multiple_of(lanes));
            if physical.full_subgroups && whole {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
        }
        let mut info =
            vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.0.device.0.layout);
        if device.0.pipeline_stats.is_some() {
            info = info.flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR);
        }
        let begun = std::time::Instant::now();
        // SAFETY: the module and layout are alive; the specialization data outlives the call.
        let pipelines = unsafe {
            device.raw().create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        }
        .map_err(|(_, code)| Error::vk("vkCreateComputePipelines", code))?;
        let took = begun.elapsed();
        // The kernel's name in a profile: the shader's, its entry point where that is not
        // `main`, and its constants.
        let mut label = self.0.name.to_string();
        if name != "main" {
            label = format!("{label}:{name}");
        }
        if !constants.is_empty() {
            let values: Vec<String> = constants.iter().map(|(_, v)| v.to_string()).collect();
            label = format!("{label}[{}]", values.join(","));
        }
        let mut spills = None;
        if let Some(stats) = &device.0.pipeline_stats {
            let statistics = pipeline_statistics(stats, pipelines[0]);
            spills = spilled(&statistics);
            if std::env::var_os("ARES_VK_PIPELINE_STATS").is_some() {
                print_pipeline_stats(&statistics, &label, required);
            }
        }
        let name: Arc<str> = Arc::from(label);
        device.count_pipeline(&name, took);
        let warp_lanes = if let Warp::Narrow(lanes) = warp { lanes } else { 32 };
        let inner = FunctionInner { module: self.clone(), raw: pipelines[0], name, warp_lanes };
        Ok((Function(Arc::new(inner)), spills))
    }
}

/// What the driver's compiler says about a pipeline: the statistics of each of its executables
/// (one, for a compute shader), by name.
type Statistics = Vec<Vec<(String, f64)>>;

fn pipeline_statistics(
    stats: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
) -> Statistics {
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    // SAFETY: the pipeline was created with the capture flags on this device.
    let Ok(executables) = (unsafe { stats.get_pipeline_executable_properties(&info) }) else {
        return Vec::new();
    };
    (0..executables.len())
        .map(|index| {
            let exe = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(index as u32);
            // SAFETY: as above; the index is one the driver listed.
            let statistics =
                unsafe { stats.get_pipeline_executable_statistics(&exe) }.unwrap_or_default();
            statistics
                .iter()
                .map(|s| {
                    let name = s
                        .name_as_c_str()
                        .map_or_else(|_| String::new(), |n| n.to_string_lossy().into_owned());
                    // SAFETY: the union member read is the one the statistic's format names.
                    let value = unsafe {
                        match s.format {
                            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                                f64::from(s.value.b32)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64 as f64,
                            vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64 as f64,
                            _ => s.value.f64,
                        }
                    };
                    (name, value)
                })
                .collect()
        })
        .collect()
}

/// The registers a pipeline's compiler spilled to memory, where the driver counts them: the
/// statistic that begins with "Spill" (Mesa's "Spills", "Spill Count").
fn spilled(statistics: &Statistics) -> Option<u64> {
    statistics
        .iter()
        .flatten()
        .filter(|(name, _)| name.to_ascii_lowercase().starts_with("spill"))
        .map(|(_, value)| *value as u64)
        .reduce(|a, b| a + b)
}

/// Prints a pipeline's statistics (`ARES_VK_PIPELINE_STATS`), which on NVIDIA are the register
/// count, the size of the machine code and the shared memory. (The driver gives no disassembly.)
fn print_pipeline_stats(statistics: &Statistics, name: &str, required: Option<u32>) {
    for executable in statistics {
        let width = required.map_or(String::new(), |n| format!(" at {n}"));
        let mut line = format!("pipeline {name}{width}:");
        for (name, value) in executable {
            line.push_str(&format!(" {name}={value}"));
        }
        eprintln!("{line}");
    }
}

struct FunctionInner {
    module: Module,
    raw: vk::Pipeline,
    /// The kernel's name in a profile.
    name: Arc<str>,
    /// The lanes of its warps, 32 unless the pipeline was made for narrower ones.
    warp_lanes: u32,
}

impl Drop for FunctionInner {
    fn drop(&mut self) {
        let device = &self.module.0.device;
        // Commands that bind the pipeline may still be recorded or running.
        let _ = device.synchronize();
        // SAFETY: nothing enqueued uses the pipeline any more; destroyed once.
        unsafe { device.raw().destroy_pipeline(self.raw, None) };
    }
}

/// A kernel that can be launched.
#[derive(Clone)]
pub struct Function(Arc<FunctionInner>);

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Function({:?})", self.0.module)
    }
}

/// The most arguments a kernel of this engine takes: as many 8-byte slots as
/// fit the 128 bytes of push constants every Vulkan device guarantees.
pub const MAX_ARGS: usize = PUSH_CONSTANT_BYTES as usize / 8;

/// The arguments of one launch, in the kernel's push constant order.
///
/// Each value is placed at the next offset that is a multiple of its size, as
/// a `std430` push constant block lays out its members, so the builder methods
/// must be called with the types the kernel declares, in its order. An address
/// is 8 bytes, a `uint`, `int` or `float` 4.
#[derive(Clone, Copy, Debug)]
pub struct Args {
    bytes: [u8; PUSH_CONSTANT_BYTES as usize],
    len: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self { bytes: [0; PUSH_CONSTANT_BYTES as usize], len: 0 }
    }
}

impl Args {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(mut self, value: &[u8]) -> Self {
        let at = self.len.next_multiple_of(value.len());
        assert!(
            at + value.len() <= self.bytes.len(),
            "a kernel takes at most {} bytes of arguments",
            self.bytes.len()
        );
        self.bytes[at..at + value.len()].copy_from_slice(value);
        self.len = at + value.len();
        self
    }

    /// A buffer address (`buffer_reference` member).
    pub fn ptr(self, value: DevicePtr) -> Self {
        self.push(&value.as_raw().to_le_bytes())
    }

    /// A `uint` member.
    pub fn u32(self, value: u32) -> Self {
        self.push(&value.to_le_bytes())
    }

    /// An `int` member.
    pub fn i32(self, value: i32) -> Self {
        self.push(&value.to_le_bytes())
    }

    /// A `uint64_t` member.
    pub fn u64(self, value: u64) -> Self {
        self.push(&value.to_le_bytes())
    }

    /// A `float` member.
    pub fn f32(self, value: f32) -> Self {
        self.push(&value.to_le_bytes())
    }

    /// The bytes to push: the arguments, padded to the 8 bytes the largest
    /// member of a block aligns to.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len.next_multiple_of(8)]
    }
}

impl Function {
    pub fn device(&self) -> &Device {
        &self.0.module.0.device
    }

    pub(crate) fn raw(&self) -> vk::Pipeline {
        self.0.raw
    }

    /// How many warps of this kernel 32 invocations make: 1 for the wide form, 2 or 4 for the
    /// narrow one with warps of 16 or 8 (`shaders/warp.glsl`).
    pub(crate) fn warps_in_32(&self) -> u32 {
        32 / self.0.warp_lanes
    }

    /// The output rows a workgroup of `invocations` computes, where each warp has rows of its own:
    /// `wide` a warp of 32, `narrow` a narrower one.
    pub(crate) fn rows_per_group(&self, invocations: u32, wide: u32, narrow: u32) -> u32 {
        match self.warps_in_32() {
            1 => invocations / 32 * wide,
            warps => invocations / 32 * warps * narrow,
        }
    }

    /// The kernel's name: its shader's, the entry point where it is not `main`, and the values
    /// of its specialization constants.
    pub fn name(&self) -> Arc<str> {
        self.0.name.clone()
    }

    /// Enqueues one launch of the kernel on `stream`: `grid` is the number of
    /// workgroups in each dimension (the workgroup size is part of the
    /// shader), `args` its push constants. A grid with a zero dimension does
    /// nothing.
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's push constant block in number, order and
    /// type. Every address argument must address live memory that this kernel
    /// may access as it does, for as long as the launch has not run; the
    /// device does not check addresses, and a wrong one can hang or reset the
    /// GPU.
    pub unsafe fn launch(&self, stream: &Stream, grid: [u32; 3], args: Args) -> Result<()> {
        stream.dispatch(self, grid, &args)
    }
}

/// A kernel whose pipeline is made on first use. The driver compiles a shader for the GPU
/// when a pipeline is made, which takes milliseconds for a small kernel and tens of them
/// for a large one; a device has hundreds (a weight kernel for each type and number of
/// activation rows, the prefill kernels), and most of them a model never runs. The runtime
/// that knows which it needs asks for them ahead of the first step ([`Lazy::get`] is the
/// same call), so that no step pays for a compilation.
pub(crate) struct Lazy {
    device: Device,
    forms: Forms,
    lanes: Lanes,
    /// The values of specialization constants ([`Lazy::specialized`]).
    constants: &'static [(u32, u32)],
    /// The kernel whose warps this one takes ([`Lazy::family`]).
    like: Option<std::sync::Arc<Lazy>>,
    cell: std::sync::OnceLock<Function>,
}

impl std::fmt::Debug for Lazy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lazy(made: {})", self.cell.get().is_some())
    }
}

impl Lazy {
    /// The device this kernel is made on.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Whether the pipeline was made, or the driver was asked for it and refused.
    #[cfg(test)]
    pub(crate) fn is_made(&self) -> bool {
        self.cell.get().is_some()
    }

    pub(crate) fn new(device: &Device, image: &'static [u8]) -> std::sync::Arc<Self> {
        Self::with(device, Forms { wide: image, narrow: None }, Lanes::Device)
    }

    /// The kernels of one weight type for several numbers of rows, whose warps may be narrower
    /// than 32 ([`warped`]). The first, the kernel of one row, which a decode step is made of,
    /// chooses for all: the order in which a warp's lanes add up is in the last bits of a row's
    /// result, which must not depend on how many rows a step has.
    pub(crate) fn family(
        device: &Device,
        forms: impl Iterator<Item = Forms>,
    ) -> Vec<std::sync::Arc<Self>> {
        let mut made: Vec<std::sync::Arc<Self>> = Vec::new();
        for forms in forms {
            let like = made.first().cloned();
            made.push(std::sync::Arc::new(Self {
                device: device.clone(),
                forms,
                lanes: Lanes::Device,
                constants: &[],
                like,
                cell: std::sync::OnceLock::new(),
            }));
        }
        made
    }

    /// A kernel that has the narrow form alone, in warps as wide as those of `first`, which must
    /// have turned out narrow when this one is launched.
    pub(crate) fn narrow_like(
        first: &std::sync::Arc<Self>,
        image: &'static [u8],
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            device: first.device.clone(),
            forms: Forms { wide: image, narrow: Some(image) },
            lanes: Lanes::Device,
            constants: &[],
            like: Some(first.clone()),
            cell: std::sync::OnceLock::new(),
        })
    }

    /// A kernel that has the narrow form alone ([`narrowed`]).
    pub(crate) fn new_narrow(device: &Device, image: &'static [u8]) -> std::sync::Arc<Self> {
        Self::with(device, Forms { wide: image, narrow: None }, Lanes::Narrow)
    }

    /// The kernels `all`, one [`Lazy::family`] or each by itself, with values for their
    /// specialization constants: pipelines of their own. A family's first chooses its warps anew.
    pub(crate) fn specialized(
        all: &[std::sync::Arc<Self>],
        constants: &'static [(u32, u32)],
    ) -> Vec<std::sync::Arc<Self>> {
        let mut made: Vec<std::sync::Arc<Self>> = Vec::new();
        for lazy in all {
            made.push(std::sync::Arc::new(Self {
                device: lazy.device.clone(),
                forms: lazy.forms,
                lanes: lazy.lanes,
                constants,
                like: lazy.like.as_ref().and_then(|_| made.first().cloned()),
                cell: std::sync::OnceLock::new(),
            }));
        }
        made
    }

    /// A kernel in the form that suits the device ([`warped`]), whose launches are the same in both.
    pub(crate) fn new_warped(device: &Device, forms: Forms) -> std::sync::Arc<Self> {
        Self::with(device, forms, Lanes::Device)
    }

    /// A kernel whose clusters are of at most 8 invocations, numbered by the workgroup's: the same
    /// SPIR-V runs in subgroups of 32, 16 and 8, and takes the widest without spills ([`warped`]).
    pub(crate) fn new_clusters(device: &Device, image: &'static [u8]) -> std::sync::Arc<Self> {
        Self::with(device, Forms { wide: image, narrow: Some(image) }, Lanes::Device)
    }

    /// A kernel written for subgroups of exactly 32 ([`Module::load_32`]).
    pub(crate) fn new_32(device: &Device, image: &'static [u8]) -> std::sync::Arc<Self> {
        Self::with(device, Forms { wide: image, narrow: None }, Lanes::Exactly32)
    }

    /// A kernel that uses no subgroup operation: its pipeline requires no width, so that the
    /// compiler picks the one that suits its registers ([`Lanes::Any`]).
    pub(crate) fn new_any(device: &Device, image: &'static [u8]) -> std::sync::Arc<Self> {
        Self::with(device, Forms { wide: image, narrow: None }, Lanes::Any)
    }

    fn with(device: &Device, forms: Forms, lanes: Lanes) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            device: device.clone(),
            forms,
            lanes,
            constants: &[],
            like: None,
            cell: std::sync::OnceLock::new(),
        })
    }

    /// The pipeline, made now if it was not yet. Two threads that ask at the same time may
    /// both make it; one is kept.
    pub(crate) fn get(&self) -> Result<&Function> {
        if let Some(function) = self.cell.get() {
            return Ok(function);
        }
        let made = match self.lanes {
            Lanes::Device => {
                let like = match self.device.physical().narrow_widths.is_empty() {
                    true => None,
                    false => self.like.as_ref().map(|first| first.get()).transpose()?,
                };
                warped(&self.device, self.forms, self.constants, like)?
            }
            Lanes::Narrow => narrowed(&self.device, self.forms.wide, self.constants)?,
            lanes => Module::load_with(&self.device, self.forms.wide, lanes)?
                .function_with("main", self.constants)?,
        };
        Ok(self.cell.get_or_init(|| made))
    }
}

/// The value of `PLAIN` in `shaders/expert_act.glsl` for an activation that is not SwiGLU without a
/// clamp.
const NOT_PLAIN: &[(u32, u32)] = &[(101, 0)];

/// Kernels that make hidden values: for a SwiGLU without a clamp, whose pipelines know that they
/// have no other, and for every other activation, made where a model has one.
#[derive(Debug, Clone)]
pub(crate) struct ByActivation {
    plain: Vec<std::sync::Arc<Lazy>>,
    other: Vec<std::sync::Arc<Lazy>>,
}

impl ByActivation {
    pub(crate) fn new(plain: Vec<std::sync::Arc<Lazy>>) -> Self {
        let other = Lazy::specialized(&plain, NOT_PLAIN);
        Self { plain, other }
    }

    /// The kernels for `activation`, in the order they were given.
    pub(crate) fn of(&self, activation: Activation) -> &[std::sync::Arc<Lazy>] {
        if activation == Activation::PLAIN { &self.plain } else { &self.other }
    }
}

/// Makes the pipelines of `all` on all cores. Where the device has narrow warps, the first of each
/// family comes before the others, which ask it for their width: made side by side, several
/// threads would each make it.
pub(crate) fn make_all(device: &Device, all: &[&std::sync::Arc<Lazy>]) -> Result<()> {
    if !device.physical().narrow_widths.is_empty() {
        let mut firsts: Vec<&std::sync::Arc<Lazy>> = Vec::new();
        for lazy in all {
            if let Some(like) = &lazy.like
                && !firsts.iter().any(|first| std::sync::Arc::ptr_eq(first, like))
            {
                firsts.push(like);
            }
        }
        crate::kernels::parallel_map(&firsts, |lazy| lazy.get().map(|_| ()))?;
    }
    crate::kernels::parallel_map(all, |lazy| lazy.get().map(|_| ())).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_laid_out_like_a_std430_block() {
        let args =
            Args::new().u32(7).ptr(DevicePtr::from_raw(0x1122_3344_5566_7788)).u32(9).f32(1.0);
        let bytes = args.as_bytes();
        // The u32 first, then padding up to the address's alignment.
        assert_eq!(&bytes[0..4], &7u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &[0; 4]);
        assert_eq!(&bytes[8..16], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&bytes[16..20], &9u32.to_le_bytes());
        assert_eq!(&bytes[20..24], &1.0f32.to_le_bytes());
        assert_eq!(bytes.len(), 24);
    }

    #[test]
    fn pushed_bytes_are_padded_to_eight() {
        let args = Args::new().ptr(DevicePtr::NULL).u32(1);
        assert_eq!(args.as_bytes().len(), 16);
        assert!(Args::new().as_bytes().is_empty());
    }

    #[test]
    #[should_panic(expected = "at most 128 bytes")]
    fn too_many_arguments_are_refused() {
        let mut args = Args::new();
        for _ in 0..=MAX_ARGS {
            args = args.u64(0);
        }
        let _ = args;
    }

    #[test]
    fn the_workgroup_is_read_from_the_spirv() {
        let image = include_bytes!(concat!(env!("OUT_DIR"), "/add_f32.spv"));
        let words = spirv_words(image).unwrap();
        assert_eq!(workgroup(&words), Workgroup::Fixed(256));
        // `local_size_x_id = 0`: the constant given when the pipeline is made, or its default.
        let image = include_bytes!(concat!(env!("OUT_DIR"), "/attn_probe.spv"));
        let shape = workgroup(&spirv_words(image).unwrap());
        assert!(matches!(shape, Workgroup::Constant { id: 0, .. }), "{shape:?}");
        assert_eq!(shape.width(&[(0, 640)]), Some(640));
        assert_eq!(shape.width(&[(1, 640), (0, 96)]), Some(96));
        // A broken module says nothing about it.
        let mut broken = words.clone();
        broken[5] &= 0xffff;
        assert_eq!(workgroup(&broken), Workgroup::Unknown);
    }

    /// Every kernel's workgroup is a whole number of warps of 32 along x (the attention probe's
    /// and the first Q4_K kernels' are constants that the host sets to such a number), so a
    /// pipeline that requires 8, 16 or 32 can ask for full subgroups.
    #[test]
    fn every_kernel_has_a_workgroup_of_whole_warps() {
        let mut checked = 0;
        for entry in std::fs::read_dir(env!("OUT_DIR")).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "spv") {
                continue;
            }
            let words = spirv_words(&std::fs::read(&path).unwrap()).unwrap();
            match workgroup(&words) {
                Workgroup::Fixed(x) => assert!(x.is_multiple_of(32), "{}: {x}", path.display()),
                Workgroup::Constant { .. } => {}
                Workgroup::Unknown => panic!("{}: no workgroup found", path.display()),
            }
            checked += 1;
        }
        assert!(checked > 100, "{checked} kernels");
    }

    #[test]
    fn spirv_is_checked_and_its_entry_points_are_found() {
        assert!(spirv_words(&[]).is_err());
        assert!(spirv_words(&[0u8; 20]).is_err());
        assert!(spirv_words(&[1, 2, 3]).is_err());
        let image = include_bytes!(concat!(env!("OUT_DIR"), "/add_f32.spv"));
        let words = spirv_words(image).unwrap();
        assert_eq!(entry_points(&words).unwrap(), ["main"]);
        // An instruction that claims to run past the end is refused instead of
        // read past it, and so is one of length zero.
        let mut broken = words.clone();
        broken[5] = (0xffff << 16) | (broken[5] & 0xffff);
        assert!(entry_points(&broken).is_err());
        broken[5] &= 0xffff;
        assert!(entry_points(&broken).is_err());
    }
}
