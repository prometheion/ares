//! What the machine is: its OS, CPU, RAM, GPUs and the backends that see
//! them. Facts the system, the CUDA driver, NVML and Vulkan report; nothing is
//! measured here and nothing is opened on a device.

use serde::Serialize;

/// The machine, as a report names it.
#[derive(Debug, Clone, Serialize)]
pub struct Machine {
    pub os: Os,
    pub cpu: Cpu,
    pub ram: Ram,
    pub cuda: Cuda,
    pub vulkan: Vulkan,
}

#[derive(Debug, Clone, Serialize)]
pub struct Os {
    /// `PRETTY_NAME` of `/etc/os-release`.
    pub name: Option<String>,
    /// The kernel's release, `uname -r`.
    pub kernel: Option<String>,
    /// The processor architecture of the build, `x86_64` or `aarch64`.
    pub arch: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct Cpu {
    pub model: Option<String>,
    /// Physical cores: distinct (package, core) pairs of `/proc/cpuinfo`.
    pub cores: Option<usize>,
    /// Logical processors the process may run on.
    pub threads: usize,
    /// The vector extensions the engine's CPU kernels pick from.
    pub features: CpuFeatures,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    /// AVX-VNNI, the 256-bit dot products of 8-bit integers.
    pub avx_vnni: bool,
    pub avx512f: bool,
    /// AVX-512 VNNI.
    pub avx512_vnni: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Ram {
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    /// `--ram`, when given.
    pub limit_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Cuda {
    /// The CUDA version the driver implements, `13.0`.
    pub driver_api: Option<String>,
    /// The version of the NVIDIA kernel module, `/sys/module/nvidia/version`.
    pub kernel_module: Option<String>,
    /// `ARES_LIBCUDA`, when it names a driver library.
    pub library: Option<String>,
    /// Why the driver could not be asked, when it could not.
    pub error: Option<String>,
    pub devices: Vec<CudaDevice>,
    /// Every ordered pair of devices.
    pub links: Vec<Link>,
    /// The GPU classes this build runs, as compute capabilities.
    pub built_classes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CudaDevice {
    pub ordinal: u32,
    pub name: String,
    /// `8.9`.
    pub compute_capability: String,
    /// The architecture's name, `Ada`.
    pub class: &'static str,
    /// Whether this build runs the device; else why not.
    pub runs: bool,
    pub refused: Option<String>,
    pub vram_bytes: u64,
    pub multiprocessors: u32,
    pub memory_bus_bits: u32,
    pub memory_clock_mhz: u32,
    pub l2_cache_bytes: u32,
    pub pci: String,
    pub pcie: Option<PcieLink>,
    /// NVML or Linux's DRM says a display is attached.
    pub display: Option<bool>,
    /// What other processes held on the device when the check began.
    pub others_bytes: Option<u64>,
}

/// A device's link to its slot, as Linux reports it.
#[derive(Debug, Clone, Serialize)]
pub struct PcieLink {
    /// `16.0 GT/s PCIe`.
    pub speed: String,
    pub width: u32,
    pub max_speed: Option<String>,
    pub max_width: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Link {
    pub from: u32,
    pub to: u32,
    pub peer_access: bool,
    /// The driver's performance rank of the link (lower is better).
    pub rank: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Vulkan {
    pub error: Option<String>,
    pub devices: Vec<VulkanDevice>,
}

impl Vulkan {
    /// The devices a check with `--devices` `devices` looks at: that option names CUDA ordinals,
    /// and a Vulkan device that is one of them (by UUID) follows it; a device that is none is taken.
    pub fn listed(&self, devices: Option<&[u32]>) -> Vec<&VulkanDevice> {
        let wanted = |ordinal: u32| devices.is_none_or(|list| list.contains(&ordinal));
        self.devices.iter().filter(|d| d.cuda_ordinal.is_none_or(wanted)).collect()
    }
}

/// Why the server does not serve on `device` among `listed`: an integrated GPU beside a discrete
/// one, which a load without `--devices` passes over (`load::devices::preferred`: it shares the
/// system's memory and is slower). The self-check's `--devices` names CUDA ordinals, so it never
/// names an integrated GPU: the rule holds here whether `--devices` was given or not.
pub fn passed_over(device: &VulkanDevice, listed: &[&VulkanDevice]) -> Option<&'static str> {
    let beside = listed.iter().any(|other| other.kind == "discrete");
    (beside && device.kind != "discrete").then_some(BESIDE_DISCRETE)
}

/// What the check says of a device that [`passed_over`] names.
pub const BESIDE_DISCRETE: &str = "the server passes it over for the discrete GPU beside it";

#[derive(Debug, Clone, Serialize)]
pub struct VulkanDevice {
    pub ordinal: u32,
    pub name: String,
    /// `NVIDIA`, `AMD`, `Intel`, else the PCI vendor id in hex.
    pub vendor: String,
    pub device_id: String,
    /// `discrete`, `integrated`, `virtual` or `other`.
    pub kind: &'static str,
    /// The Vulkan version the device implements.
    pub api_version: String,
    /// The driver's version, decoded by its vendor's scheme.
    pub driver_version: String,
    pub vram_bytes: u64,
    pub pci: Option<String>,
    /// The CUDA device that is the same GPU, by UUID.
    pub cuda_ordinal: Option<u32>,
    /// The driver by its own name and version text, `radv`, `Mesa 25.2.4`.
    pub driver_name: Option<String>,
    pub driver_info: Option<String>,
    /// The subgroup width the kernels see, the range a pipeline may require,
    /// and the width the engine requires where it is not the device's own.
    pub subgroup_size: u32,
    pub subgroup_range: Option<[u32; 2]>,
    pub required_subgroup: Option<u32>,
    pub shader_float16: Option<bool>,
    pub shader_float64: Option<bool>,
    /// The cooperative matrix shapes, `16x16x16 F16*F16+F32=F32`.
    pub cooperative_matrix: Vec<String>,
    pub integer_dot_product: bool,
    /// Why the engine cannot use the device, and why its weight kernels, its
    /// attention and its sampler cannot run there; `null` where they can.
    pub unusable: Option<String>,
    pub quantized_unsupported: Option<String>,
    pub attention_unsupported: Option<String>,
    pub sampler_unsupported: Option<String>,
}

/// What `machine.cuda.error` and `machine.vulkan.error` say until their drivers are asked.
pub const NOT_ASKED: &str = "the check had not asked this driver yet";

/// The machine without its GPUs: what no driver is asked for (the OS, the CPU and the
/// RAM, `ram_limit` being `--ram`), so that a report holds it before a driver is loaded
/// that may crash the process. [`cuda`] and [`vulkan`] fill in the rest.
pub fn host(ram_limit: Option<u64>) -> Machine {
    Machine {
        os: os(),
        cpu: cpu(),
        ram: ram(ram_limit),
        cuda: Cuda {
            driver_api: None,
            kernel_module: None,
            library: None,
            error: Some(NOT_ASKED.into()),
            devices: Vec::new(),
            links: Vec::new(),
            built_classes: Vec::new(),
        },
        vulkan: Vulkan { error: Some(NOT_ASKED.into()), devices: Vec::new() },
    }
}

fn read(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|text| text.trim().to_owned())
}

fn os() -> Os {
    let name = std::fs::read_to_string("/etc/os-release").ok().and_then(|text| {
        text.lines()
            .find_map(|line| line.strip_prefix("PRETTY_NAME="))
            .map(|value| value.trim_matches('"').to_owned())
    });
    Os { name, kernel: read("/proc/sys/kernel/osrelease"), arch: std::env::consts::ARCH }
}

fn cpu() -> Cpu {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (model, cores) = cpu_info(&info);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    Cpu { model, cores, threads, features: features() }
}

/// The model name and the number of physical cores in the text of
/// `/proc/cpuinfo`.
fn cpu_info(info: &str) -> (Option<String>, Option<usize>) {
    let value = |line: &str| line.split_once(':').map(|(_, v)| v.trim().to_owned());
    let model = info.lines().find(|l| l.starts_with("model name")).and_then(value);
    let mut cores = std::collections::BTreeSet::new();
    let mut package = String::new();
    for line in info.lines() {
        if line.starts_with("physical id") {
            package = value(line).unwrap_or_default();
        } else if line.starts_with("core id") {
            cores.insert((package.clone(), value(line).unwrap_or_default()));
        }
    }
    (model, (!cores.is_empty()).then_some(cores.len()))
}

#[cfg(target_arch = "x86_64")]
fn features() -> CpuFeatures {
    CpuFeatures {
        avx2: is_x86_feature_detected!("avx2"),
        fma: is_x86_feature_detected!("fma"),
        f16c: is_x86_feature_detected!("f16c"),
        avx_vnni: is_x86_feature_detected!("avxvnni"),
        avx512f: is_x86_feature_detected!("avx512f"),
        avx512_vnni: is_x86_feature_detected!("avx512vnni"),
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn features() -> CpuFeatures {
    CpuFeatures::default()
}

fn ram(limit: Option<u64>) -> Ram {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    Ram {
        total_bytes: meminfo(&info, "MemTotal"),
        available_bytes: meminfo(&info, "MemAvailable"),
        limit_bytes: limit,
    }
}

/// A line of `/proc/meminfo` in bytes.
pub(crate) fn meminfo(info: &str, key: &str) -> Option<u64> {
    let line = info.lines().find(|line| line.split(':').next() == Some(key))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// The name of the architecture of a compute capability.
pub fn class_of(major: u32, minor: u32) -> &'static str {
    match (major, minor) {
        (7, 0 | 2) => "Volta",
        (7, 5) => "Turing",
        (8, 0 | 6 | 7) => "Ampere",
        (8, 9) => "Ada",
        (9, _) => "Hopper",
        (10..=12, _) => "Blackwell",
        (major, _) if major < 7 => "older than Volta",
        _ => "newer than Blackwell",
    }
}

fn pcie(pci: &str) -> Option<PcieLink> {
    let base = format!("/sys/bus/pci/devices/{pci}");
    let speed = read(&format!("{base}/current_link_speed"))?;
    let width = read(&format!("{base}/current_link_width"))?.parse().ok()?;
    Some(PcieLink {
        speed,
        width,
        max_speed: read(&format!("{base}/max_link_speed")),
        max_width: read(&format!("{base}/max_link_width")).and_then(|w| w.parse().ok()),
    })
}

/// The CUDA driver and its devices.
pub fn cuda() -> Cuda {
    let library = std::env::var_os(ares_cuda::LIBRARY_ENV).map(|p| p.to_string_lossy().into());
    let mut cuda = Cuda {
        driver_api: None,
        kernel_module: read("/sys/module/nvidia/version"),
        library,
        error: None,
        devices: Vec::new(),
        links: Vec::new(),
        built_classes: ares_cuda::BUILT_CLASSES
            .iter()
            .map(|(major, minor)| format!("{major}.{minor}"))
            .collect(),
    };
    let known = match ares_cuda::devices() {
        Ok(known) => known,
        Err(error) => {
            cuda.error = Some(error.to_string());
            return cuda;
        }
    };
    cuda.driver_api =
        ares_cuda::driver_version().ok().map(|(major, minor)| format!("{major}.{minor}"));
    for info in &known {
        let (major, minor) = info.compute_capability;
        let refused = info.check_class().err().map(|e| e.to_string());
        let pci = info.pci.to_string();
        let used = ares_cuda::device_use(info.pci).ok();
        let display = used
            .as_ref()
            .map(|u| u.display)
            .map(|nvml| nvml || !ares_cuda::vram::displays(info.pci).is_empty());
        cuda.devices.push(CudaDevice {
            ordinal: info.ordinal,
            name: info.name.clone(),
            compute_capability: format!("{major}.{minor}"),
            class: class_of(major, minor),
            runs: refused.is_none(),
            refused,
            vram_bytes: info.total_memory,
            multiprocessors: info.multiprocessors,
            memory_bus_bits: info.memory_bus_width_bits,
            memory_clock_mhz: info.memory_clock_khz / 1000,
            l2_cache_bytes: info.l2_cache_bytes,
            pcie: pcie(&pci),
            pci,
            display,
            others_bytes: used.map(|u| u.others_bytes()),
        });
    }
    for a in &known {
        for b in &known {
            if a.ordinal != b.ordinal {
                let (access, rank) = ares_cuda::peer_access(a.ordinal, b.ordinal)
                    .map_or((false, None), |(access, rank)| (access, Some(rank)));
                cuda.links.push(Link { from: a.ordinal, to: b.ordinal, peer_access: access, rank });
            }
        }
    }
    cuda
}

/// The vendor of a PCI vendor id.
fn vendor(id: u32) -> String {
    match id {
        0x10de => "NVIDIA".into(),
        0x1002 => "AMD".into(),
        0x8086 => "Intel".into(),
        0x13b5 => "ARM".into(),
        0x5143 => "Qualcomm".into(),
        0x106b => "Apple".into(),
        other => format!("{other:#06x}"),
    }
}

/// A driver version in its vendor's encoding: NVIDIA packs 10, 8, 8 and 6
/// bits; the others (Mesa among them) use Vulkan's own 10, 10 and 12.
fn driver_version(vendor: u32, version: u32) -> String {
    if vendor == 0x10de {
        format!("{}.{}.{}", version >> 22, (version >> 14) & 0xff, (version >> 6) & 0xff)
    } else {
        format!("{}.{}.{}", version >> 22, (version >> 12) & 0x3ff, version & 0xfff)
    }
}

/// The Vulkan devices, by the loader and their drivers.
pub fn vulkan() -> Vulkan {
    let devices = match ares_vulkan::devices() {
        Ok(devices) => devices,
        Err(error) => return Vulkan { error: Some(error.to_string()), devices: Vec::new() },
    };
    // The CUDA devices by UUID, to name the same GPU in both.
    let uuids: Vec<([u8; 16], u32)> = ares_cuda::devices()
        .map(|known| known.iter().map(|info| (info.uuid, info.ordinal)).collect())
        .unwrap_or_default();
    let reports = ares_vulkan::device_reports().unwrap_or_default();
    let devices = devices
        .into_iter()
        .enumerate()
        .map(|(index, info)| {
            let (major, minor, patch) = info.api_version;
            let report = reports.get(index);
            VulkanDevice {
                ordinal: info.ordinal,
                vendor: vendor(info.vendor_id),
                device_id: format!("{:#06x}", info.device_id),
                kind: match info.device_type {
                    ares_vulkan::DeviceType::Discrete => "discrete",
                    ares_vulkan::DeviceType::Integrated => "integrated",
                    ares_vulkan::DeviceType::Virtual => "virtual",
                    ares_vulkan::DeviceType::Other => "other",
                },
                api_version: format!("{major}.{minor}.{patch}"),
                driver_version: driver_version(info.vendor_id, info.driver_version),
                vram_bytes: info.total_memory,
                pci: info.pci.map(|pci| pci.to_string()),
                cuda_ordinal: uuids.iter().find(|(uuid, _)| *uuid == info.uuid).map(|(_, o)| *o),
                driver_name: report.map(|r| r.driver_name.clone()),
                driver_info: report.map(|r| r.driver_info.clone()),
                subgroup_size: info.subgroup_size,
                subgroup_range: report.and_then(|r| r.subgroup_range).map(|(a, b)| [a, b]),
                required_subgroup: report.and_then(|r| r.required_subgroup),
                shader_float16: report.map(|r| r.shader_float16),
                shader_float64: report.map(|r| r.shader_float64),
                cooperative_matrix: report
                    .map(|r| r.cooperative_matrix.clone())
                    .unwrap_or_default(),
                integer_dot_product: info.integer_dot_product,
                unusable: report.and_then(|r| r.unusable.clone()),
                quantized_unsupported: report.and_then(|r| r.quantized_unsupported.clone()),
                attention_unsupported: report.and_then(|r| r.attention_unsupported.clone()),
                sampler_unsupported: report.and_then(|r| r.sampler_unsupported.clone()),
                name: info.name,
            }
        })
        .collect();
    Vulkan { error: None, devices }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpuinfo_gives_the_model_and_the_physical_cores() {
        let info = "processor\t: 0\nmodel name\t: AMD Ryzen 7 7700\nphysical id\t: 0\n\
                    core id\t\t: 0\n\nprocessor\t: 1\nmodel name\t: AMD Ryzen 7 7700\n\
                    physical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 2\nphysical id\t: 0\n\
                    core id\t\t: 1\n";
        assert_eq!(cpu_info(info), (Some("AMD Ryzen 7 7700".into()), Some(2)));
        assert_eq!(cpu_info(""), (None, None));
    }

    #[test]
    fn meminfo_is_read_in_bytes() {
        let info = "MemTotal:       32768 kB\nMemFree:  1 kB\nMemAvailable:   16384 kB\n";
        assert_eq!(meminfo(info, "MemTotal"), Some(32 << 20));
        assert_eq!(meminfo(info, "MemAvailable"), Some(16 << 20));
        assert_eq!(meminfo(info, "Mem"), None);
    }

    #[test]
    fn classes_and_driver_versions_are_named() {
        assert_eq!(class_of(8, 6), "Ampere");
        assert_eq!(class_of(8, 9), "Ada");
        assert_eq!(class_of(12, 0), "Blackwell");
        assert_eq!(class_of(6, 1), "older than Volta");
        // NVIDIA 580.95.5 and Mesa 25.2.4, as their drivers encode them.
        assert_eq!(driver_version(0x10de, (580 << 22) | (95 << 14) | (5 << 6)), "580.95.5");
        assert_eq!(driver_version(0x1002, (25 << 22) | (2 << 12) | 4), "25.2.4");
        assert_eq!(vendor(0x1002), "AMD");
        assert_eq!(vendor(0x1234), "0x1234");
    }
}
